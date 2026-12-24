from __future__ import annotations

import functools
import re
import threading
import warnings
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import IntEnum
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, TypeVar

from . import _columns
from ._errors import GigaVectorError, _reason
from ._ffi import ffi, lib
from ._graph import GraphAlgorithms, GraphPath, GraphView, _take_path
from .retry import GRAPH_RETRY, NETWORK_RETRY, RetryPolicy, VECTOR_RETRY, call_with_retry

CData = Any
_Self = TypeVar("_Self")

_ID_KEY = "chunk_id"
_BATCH_REASONS = {
    -1: "malformed (missing or wrong-sized vector, empty id, or text holding a NUL character)",
    -2: "the vector holds NaN or infinity",
    -3: "a resource limit (max vectors or memory) is reached",
    -4: "the index or the write-ahead log refused the row",
    -5: "the id is already in use",
}


class DatabaseOpenError(GigaVectorError):
    """A database could not be opened."""


class InvalidRowError(GigaVectorError, ValueError):
    """A row the database will never accept, such as one holding NaN."""

    retryable = False


class DuplicateIdError(InvalidRowError):
    """An insert named an id that is already in use; ``upsert`` replaces the row instead."""


class BatchError(GigaVectorError):
    """Some rows of a batch were refused; the others were added.

    Attributes:
        indices: Slot of each row, or None where it was refused.
        statuses: 0 for each added row, else the negative code of its refusal.
    """

    retryable = False

    def __init__(self, indices: list[int | None], statuses: list[int]) -> None:
        self.indices = indices
        self.statuses = statuses
        bad = [i for i, s in enumerate(statuses) if s != 0]
        super().__init__(f"{len(bad)} of {len(statuses)} rows were refused; "
                         f"row {bad[0]}: {_BATCH_REASONS.get(statuses[bad[0]], 'unknown reason')}")


class ImportReport(int):
    """Outcome of a file import; compares equal to 0, the value earlier versions returned."""

    imported: int
    skipped: int
    errors: int

    @classmethod
    def _of(cls, report: CData) -> "ImportReport":
        self = cls(0)
        self.imported, self.skipped, self.errors = int(report.imported), int(report.skipped), int(report.errors)
        return self

    def __repr__(self) -> str:
        return f"ImportReport(imported={self.imported}, skipped={self.skipped}, errors={self.errors})"


def _row_error(status: int) -> GigaVectorError:
    """The exception for one row refused with ``status``."""
    kind = {-1: InvalidRowError, -2: InvalidRowError, -5: DuplicateIdError}.get(status, GigaVectorError)
    text = _BATCH_REASONS.get(status, "insert failed")
    return kind(_reason(text) if status in (-3, -4) else text)


class _Closeable:
    """Context manager that calls ``close`` on exit."""

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self: _Self) -> _Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _AutoClose:
    """Calls ``close`` when the object is collected."""

    def close(self) -> None:
        raise NotImplementedError

    def __del__(self) -> None:
        self.close()


def _depend(child: Any, slot: Any, parent: Any) -> None:
    """Keep ``parent`` alive in ``slot`` of ``child``, and close ``child`` before ``parent`` closes."""
    child.__dict__.setdefault("_parents", {})[slot] = parent
    if parent is not None:
        parent.__dict__.setdefault("_dependents", weakref.WeakSet()).add(child)


def _close_dependents(parent: Any) -> None:
    """Close what still uses the C object of ``parent``."""
    for child in list(parent.__dict__.get("_dependents", ())):
        if any(held is parent for held in child._parents.values()):
            child.close()


def _pairs(metadata: Any, keepalive: list) -> tuple[CData, CData, int]:
    """Metadata as parallel C key and value arrays."""
    if not metadata:
        return ffi.NULL, ffi.NULL, 0
    keys = ffi.new("const char *[]", [_cstr(str(k), keepalive) for k in metadata])
    values = ffi.new("const char *[]", [_cstr(_metadata_value(v), keepalive) for v in metadata.values()])
    keepalive.extend((keys, values))
    return keys, values, len(metadata)


def _cstr(s: str | bytes | None, keepalive: list) -> CData:
    """Convert a Python string to a CFFI ``char[]`` and prevent GC.

    The returned cdata pointer is appended to *keepalive* so that the
    caller can ensure the underlying buffer lives long enough.
    """
    if s is None:
        return ffi.NULL
    b = s.encode() if isinstance(s, str) else s
    p = ffi.new("char[]", b)
    keepalive.append(p)
    return p


def _str(ptr: CData, default: Any = "") -> Any:
    """Decode a C string, or return ``default`` for NULL."""
    return ffi.string(ptr).decode() if ptr != ffi.NULL else default


def build_features() -> frozenset[str]:
    """Optional parts compiled into the loaded library.

    ``curl`` serves S3, LLM and embedding providers, webhooks and SSO; ``openssl`` serves TLS, encrypted
    backups and token checks; ``microhttpd`` serves the REST ``Server``; also ``zlib`` and ``rdkafka``.
    """
    return frozenset(ffi.string(lib.gv_build_features()).decode().split())


def allocator_stats() -> dict:
    """Return the process-wide allocator counters from the gv_alloc choke point.

    The ``enabled`` flag is ``False`` unless the library was built with
    ``-DGV_PROFILE_ALLOC`` (byte/count fields are then all zero). Keys:
    ``enabled, live_bytes, peak_bytes, total_bytes, alloc_count, free_count,
    realloc_count``.
    """
    s = ffi.new("GV_AllocStats *")
    lib.gv_alloc_stats(s)
    return {
        "enabled": bool(lib.gv_alloc_stats_enabled()),
        "live_bytes": int(s.live_bytes),
        "peak_bytes": int(s.peak_bytes),
        "total_bytes": int(s.total_bytes),
        "alloc_count": int(s.alloc_count),
        "free_count": int(s.free_count),
        "realloc_count": int(s.realloc_count),
    }


class IndexType(IntEnum):
    KDTREE = 0
    HNSW = 1
    IVFPQ = 2
    SPARSE = 3
    FLAT = 4
    IVFFLAT = 5
    PQ = 6
    LSH = 7
    IVFSQ8 = 8
    IVFTURBOQUANT = 9
    DISKANN = 10
    IVFDISK = 11
    RABITQ = 12


class DistanceType(IntEnum):
    EUCLIDEAN = 0
    COSINE = 1
    DOT_PRODUCT = 2
    MANHATTAN = 3
    HAMMING = 4
    JACCARD = 5


def suggest_index(
    dimension: int,
    expected_count: int,
    *,
    max_memory_bytes: int = 0,
    bytes_per_vector: int = 0,
) -> IndexType:
    """Recommend an index type for the given workload."""
    if max_memory_bytes > 0 or bytes_per_vector > 0:
        idx = lib.gv_index_suggest_with_budget(
            dimension, expected_count, max_memory_bytes, bytes_per_vector
        )
    else:
        idx = lib.gv_index_suggest(dimension, expected_count)
    return IndexType(int(idx))


@dataclass(frozen=True)
class Vector:
    data: list[float]
    metadata: dict[str, str]


@dataclass(frozen=True)
class SearchHit:
    distance: float
    vector: Vector
    id: int = -1

    @property
    def point_id(self) -> str | None:
        """The row's string id, or None when it was added without one (``id`` is its slot)."""
        return self.vector.metadata.get(_ID_KEY)


@dataclass(frozen=True)
class Record:
    """One stored row. ``metadata`` includes the id under ``"chunk_id"``, where it is kept."""

    id: str | None
    vector: list[float]
    metadata: dict[str, str]
    index: int


@dataclass(frozen=True)
class TextHit:
    """One row found by text or hybrid search; higher scores are better.

    Hybrid search also sets ``vector_score`` and ``text_score`` for the sides that found the row.
    """

    index: int
    id: str | None
    score: float
    metadata: dict[str, str]
    vector_score: float | None = None
    text_score: float | None = None


@dataclass(frozen=True)
class DBStats:
    total_inserts: int
    total_queries: int
    total_range_queries: int
    total_wal_records: int


@dataclass
class HNSWConfig:
    M: int = 16
    ef_construction: int = 200
    ef_search: int = 50
    max_level: int = 16
    use_binary_quant: bool = False
    quant_rerank: int = 0
    use_acorn: bool = False
    acorn_hops: int = 1
    distance_type: DistanceType = DistanceType.EUCLIDEAN


@dataclass
class ScalarQuantConfig:
    bits: int = 8
    per_dimension: bool = False


@dataclass
class IVFPQConfig:
    nlist: int = 64
    m: int = 8
    nbits: int = 8
    nprobe: int = 4
    train_iters: int = 25
    default_rerank: int = 200
    use_cosine: bool = False
    use_scalar_quant: bool = False
    scalar_quant_config: Optional[ScalarQuantConfig] = None
    oversampling_factor: float = 3.0
    use_opq: bool = False

    def __post_init__(self) -> None:
        if self.scalar_quant_config is None:
            self.scalar_quant_config = ScalarQuantConfig()


@dataclass
class IVFFlatConfig:
    nlist: int = 64
    nprobe: int = 4
    train_iters: int = 15
    use_cosine: bool = False


@dataclass
class IVFDiskConfig:
    nlist: int = 0
    nprobe: int = 0
    train_iters: int = 10
    cache_size_mb: int = 256
    sector_size: int = 4096
    max_list_bytes: int = 2 * 1024 * 1024
    head_wal_checkpoint_bytes: int = 10 * 1024 * 1024
    head_checkpoint_interval_sec: int = 300
    head_ratio: float = 0.2
    border_ratio: float = 1.15
    use_hnsw_head: bool = False
    use_sq8: bool = False


@dataclass
class IVFSQ8Config:
    nlist: int = 64
    nprobe: int = 4
    train_iters: int = 15
    use_cosine: bool = False
    per_dimension: bool = False
    default_rerank: int = 200


class TurboQuantRotation(IntEnum):
    AUTO = 0
    FHWT = 1
    QR = 2


@dataclass
class TurboQuantConfig:
    bits: int = 8
    projections: int = 0
    seed: int = 42
    use_qjl: bool = True
    rotation: TurboQuantRotation = TurboQuantRotation.AUTO


@dataclass
class IVFTurboQuantConfig:
    nlist: int = 64
    nprobe: int = 4
    train_iters: int = 15
    use_cosine: bool = False
    default_rerank: int = 200
    turbo: TurboQuantConfig | None = None

    def __post_init__(self) -> None:
        if self.turbo is None:
            self.turbo = TurboQuantConfig()


@dataclass
class PQConfig:
    m: int = 8
    nbits: int = 8
    train_iters: int = 15


@dataclass
class LSHConfig:
    num_tables: int = 8
    num_hash_bits: int = 4
    seed: int = 42
    bucket_width: float = 4.0


@dataclass
class SearchParams:
    ef_search: int = 0
    nprobe: int = 0
    rerank_top: int = 0


@dataclass(frozen=True)
class ScrollEntry:
    index: int
    data: list[float]
    metadata: dict[str, str]


def _metadata_to_dict(meta_ptr: CData) -> dict[str, str]:
    """Convert a C GV_Metadata linked list to a Python dict."""
    if meta_ptr == ffi.NULL:
        return {}
    out: dict[str, str] = {}
    cur = meta_ptr
    while cur != ffi.NULL:
        try:
            key = _str(cur.key)
            value = _str(cur.value)
            if key:
                out[key] = value
        except (UnicodeDecodeError, AttributeError):
            pass
        cur = cur.next
    return out


try:
    import numpy as _np
except ImportError:
    _np = None


def _as_float_buffer(values: Any) -> CData:
    """Return a C ``float[]`` view of ``values``, without copying when possible."""
    if _np is not None and not isinstance(values, (list, tuple)):
        arr = _np.ascontiguousarray(values, dtype=_np.float32)
        return ffi.from_buffer("float[]", arr)
    if isinstance(values, memoryview) and values.format == "f" and values.c_contiguous:
        return ffi.from_buffer("float[]", values)
    return ffi.new("float[]", list(values))


def _check_dim(vec: Sequence[float], dimension: int) -> None:
    """Raise ValueError unless ``vec`` holds ``dimension`` values."""
    if len(vec) != dimension:
        raise ValueError(f"expected vector of dim {dimension}, got {len(vec)}")


def _float_rows(rows: Sequence[Sequence[float]], dimension: int) -> CData:
    """C ``float[]`` of ``rows`` back to back; ValueError unless each holds ``dimension`` values."""
    for row in rows:
        _check_dim(row, dimension)
    return ffi.new("float[]", [v for row in rows for v in row])


def _saved_dimension(path: str, magic_len: int) -> int:
    """Dimension stored after the magic and the version of a file that C has just loaded."""
    with open(path, "rb") as f:
        f.seek(magic_len + 4)
        return int.from_bytes(f.read(8), "little")


def _metadata_value(value: Any) -> bytes:
    """Encode a metadata value as the UTF-8 string the C layer stores."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, bool):
        return b"true" if value else b"false"
    return str(value).encode()


_FILTER_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*\Z")
_FILTER_OPS = {"$eq": "==", "$ne": "!=", "$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}


def _filter_literal(value: Any) -> str:
    """Render a Python value as a literal of the C filter grammar."""
    if isinstance(value, bool):
        return '"true"' if value else '"false"'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("filter values must be finite numbers")
        text = repr(value)
        if "e" in text or "E" in text:
            text = f"{value:.17f}".rstrip("0").rstrip(".")
        return text
    text = value.decode() if isinstance(value, bytes) else str(value)
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _where_to_expr(where: dict) -> str:
    """Translate a Chroma/Mongo-style ``where`` dict into a filter expression."""
    clauses = []
    for key, cond in where.items():
        if key in ("$and", "$or"):
            parts = [_where_to_expr(c) for c in cond]
            if not parts:
                raise ValueError(f"{key} needs at least one condition")
            joiner = " AND " if key == "$and" else " OR "
            clauses.append("(" + joiner.join(parts) + ")")
            continue
        if key == "$not":
            clauses.append("NOT (" + _where_to_expr(cond) + ")")
            continue
        if not _FILTER_FIELD.match(key):
            raise ValueError(f"invalid filter field name {key!r}")
        if not isinstance(cond, dict):
            clauses.append(f"{key} == {_filter_literal(cond)}")
            continue
        for op, arg in cond.items():
            if op in _FILTER_OPS:
                clauses.append(f"{key} {_FILTER_OPS[op]} {_filter_literal(arg)}")
            elif op in ("$in", "$nin"):
                items = ", ".join(_filter_literal(v) for v in arg)
                expr = f"{key} IN [{items}]"
                clauses.append(expr if op == "$in" else f"NOT ({expr})")
            elif op == "$exists":
                clauses.append(f"{key} IS NOT NULL" if arg else f"{key} IS NULL")
            else:
                raise ValueError(f"unsupported filter operator {op!r}")
    if not clauses:
        raise ValueError("empty filter")
    return clauses[0] if len(clauses) == 1 else "(" + " AND ".join(clauses) + ")"


def _filter_text(filter_expr: Any) -> bytes:
    """Accept a filter expression string or a ``where`` dict; return encoded text."""
    if isinstance(filter_expr, dict):
        return _where_to_expr(filter_expr).encode()
    return filter_expr.encode()


def _copy_vector(vec_ptr: CData) -> Vector:
    """Copy a C GV_Vector into a Python Vector."""
    try:
        if vec_ptr == ffi.NULL:
            return Vector(data=[], metadata={})
        dim = int(vec_ptr.dimension)
        if dim == 0:
            return Vector(data=[], metadata={})
        if dim < 0 or dim > 100000:
            raise ValueError(f"Invalid vector dimension: {dim}")
        if vec_ptr.data == ffi.NULL:
            return Vector(data=[], metadata={})
        data = ffi.unpack(vec_ptr.data, dim)
        metadata = _metadata_to_dict(vec_ptr.metadata)
        return Vector(data=data, metadata=metadata)
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        return Vector(data=[], metadata={})


def _copy_sparse_vector(sv_ptr: CData, dim: int) -> Vector:
    """Expand a C GV_SparseVector into a dense Python Vector."""
    if sv_ptr == ffi.NULL:
        return Vector(data=[], metadata={})
    nnz = int(sv_ptr.nnz)
    data = [0.0] * dim
    for i in range(nnz):
        ent = sv_ptr.entries[i]
        idx = int(ent.index)
        if 0 <= idx < dim:
            data[idx] = float(ent.value)
    metadata = _metadata_to_dict(sv_ptr.metadata)
    return Vector(data=data, metadata=metadata)


def _struct(ctype: str, config: Any, names: Mapping[str, str] | None = None, **replaced: Any) -> CData:
    """A C config from the dataclass ``config``; ``names`` maps fields the C struct spells differently."""
    values = {f.name: bool(getattr(config, f.name)) if f.type == "bool" else getattr(config, f.name)
              for f in fields(config)}
    values.update(replaced)
    return ffi.new(ctype, {(names or {}).get(name, name): value for name, value in values.items()})


_ROWLESS = frozenset({IndexType.IVFPQ, IndexType.IVFFLAT, IndexType.IVFSQ8, IndexType.IVFTURBOQUANT,
                      IndexType.PQ, IndexType.SPARSE})


def _text_options(prefix: str, fuzzy: int | str) -> CData:
    """GV_TextSearchOptions for the ``prefix`` and ``fuzzy`` arguments of a text search."""
    modes = ("off", "last", "star")
    if prefix not in modes:
        raise ValueError("prefix must be 'off', 'last' or 'star'")
    if fuzzy not in (0, 1, 2, "auto"):
        raise ValueError("fuzzy must be 0, 1, 2 or 'auto'")
    opts = ffi.new("GV_TextSearchOptions *")
    lib.text_search_options_init(opts)
    opts.prefix = modes.index(prefix)
    opts.fuzzy = -1 if fuzzy == "auto" else fuzzy
    return opts


class Database(_Closeable):
    """GigaVector database for storing and querying high-dimensional vectors."""

    _db: CData
    dimension: int
    path: str | None = None
    _closed: bool
    _owned: bool
    _retry_policy: RetryPolicy

    def __init__(
        self,
        handle: CData,
        dimension: int,
        retry_policy: Optional[RetryPolicy] = None,
        *,
        owned: bool = True,
    ) -> None:
        self._db = handle
        self.dimension = int(dimension)
        self._closed = False
        self._owned = owned
        self._use_cv = threading.Condition()
        self._in_flight = 0
        self._tls = threading.local()
        self._retry_policy = retry_policy if retry_policy is not None else VECTOR_RETRY

    @classmethod
    def borrow(cls, handle: CData, dimension: int) -> Database:
        """Wrap a non-owning C database handle (e.g. from replication read routing)."""
        return cls(handle, dimension, owned=False)

    @classmethod
    def open(cls, path: str | None, dimension: int, index: IndexType = IndexType.KDTREE,
             hnsw_config: HNSWConfig | None = None, ivfpq_config: IVFPQConfig | None = None,
             ivfflat_config: IVFFlatConfig | None = None, ivfdisk_config: IVFDiskConfig | None = None,
             ivfsq8_config: IVFSQ8Config | None = None,
             ivfturboquant_config: IVFTurboQuantConfig | None = None,
             pq_config: PQConfig | None = None, lsh_config: LSHConfig | None = None,
             retry_policy: Optional[RetryPolicy] = None) -> Database:
        """
        Open a database instance.

        Args:
            path: File path for persistent storage. Use None for in-memory database.
            dimension: Vector dimension (must be consistent for all vectors).
            index: Index type to use. Defaults to KDTREE.
            hnsw_config: Optional HNSW configuration. Only used when index is HNSW.
            ivfpq_config: Optional IVFPQ configuration. Only used when index is IVFPQ.
            ivfflat_config: Optional IVF-Flat configuration. Only used when index is IVFFLAT.
            ivfsq8_config: Optional IVF-SQ8 configuration. Only used when index is IVFSQ8.
            ivfturboquant_config: Optional IVF-TurboQuant configuration. Only used when index is IVFTURBOQUANT.
            pq_config: Optional PQ configuration. Only used when index is PQ.
            lsh_config: Optional LSH configuration. Only used when index is LSH.
            retry_policy: Retries for inserts that fail for a passing reason. Defaults to two.

        Returns:
            Database instance

        Raises:
            DatabaseOpenError: With the reason, such as a dimension mismatch, a damaged file, or a
                database that is already open.
        """
        c_path = path.encode("utf-8") if path is not None else ffi.NULL

        if hnsw_config is not None and index == IndexType.HNSW:
            config = _struct("GV_HNSWConfig *", hnsw_config, {
                "ef_construction": "efConstruction", "ef_search": "efSearch", "max_level": "maxLevel"})
            db = lib.gv_db_open_with_hnsw_config(c_path, dimension, int(index), config)
        elif ivfpq_config is not None and index == IndexType.IVFPQ:
            sq_config = _struct("GV_ScalarQuantConfig *", ivfpq_config.scalar_quant_config or ScalarQuantConfig())
            config = _struct("GV_IVFPQConfig *", ivfpq_config, scalar_quant_config=sq_config[0])
            db = lib.gv_db_open_with_ivfpq_config(c_path, dimension, int(index), config)
        elif ivfflat_config is not None and index == IndexType.IVFFLAT:
            config = _struct("GV_IVFFlatConfig *", ivfflat_config)
            db = lib.gv_db_open_with_ivfflat_config(c_path, dimension, int(index), config)
        elif ivfdisk_config is not None and index == IndexType.IVFDISK:
            if path is None:
                raise ValueError("IVFDisk requires a filesystem path")
            data_dir = ffi.new("char[]", (path + ".ivfdisk").encode("utf-8"))
            config = _struct("GV_IVFDiskConfig *", ivfdisk_config, data_dir=data_dir)
            db = lib.gv_db_open_with_ivfdisk_config(c_path, dimension, int(index), config)
        elif index == IndexType.IVFDISK and path is not None:
            db = lib.gv_db_open(c_path, dimension, int(index))
        elif ivfsq8_config is not None and index == IndexType.IVFSQ8:
            config = _struct("GV_IVFSQ8Config *", ivfsq8_config)
            db = lib.gv_db_open_with_ivfsq8_config(c_path, dimension, int(index), config)
        elif ivfturboquant_config is not None and index == IndexType.IVFTURBOQUANT:
            turbo = ivfturboquant_config.turbo or TurboQuantConfig()
            projections = turbo.projections if turbo.projections > 0 else max(dimension // 4, 2)
            turbo_cfg = _struct("GV_TurboQuantConfig *", turbo, projections=projections)
            config = _struct("GV_IVFTurboQuantConfig *", ivfturboquant_config, turbo=turbo_cfg[0])
            db = lib.gv_db_open_with_ivfturboquant_config(c_path, dimension, int(index), config)
        elif pq_config is not None and index == IndexType.PQ:
            config = _struct("GV_PQConfig *", pq_config)
            db = lib.gv_db_open_with_pq_config(c_path, dimension, int(index), config)
        elif lsh_config is not None and index == IndexType.LSH:
            config = _struct("GV_LSHConfig *", lsh_config)
            db = lib.gv_db_open_with_lsh_config(c_path, dimension, int(index), config)
        else:
            db = lib.gv_db_open(c_path, dimension, int(index))
        
        if db == ffi.NULL:
            raise DatabaseOpenError(_reason(f"cannot open {path or 'an in-memory database'}"))
        self = cls(db, int(lib.gv_database_dimension(db)) or dimension, retry_policy)
        self.path = path
        return self

    @classmethod
    def open_auto(cls, path: str | None, dimension: int,
                  expected_count: int | None = None,
                  hnsw_config: HNSWConfig | None = None,
                  ivfpq_config: IVFPQConfig | None = None) -> Database:
        """Open a database and automatically choose a reasonable index type.

        Args:
            path: Optional path for persistence (None for in-memory).
            dimension: Vector dimensionality.
            expected_count: Optional estimate of the number of vectors.
            hnsw_config: Optional HNSW configuration (used if HNSW is selected).
            ivfpq_config: Optional IVFPQ configuration (used if IVFPQ is selected).

        Returns:
            Database instance with automatically selected index type.
        """
        index = suggest_index(dimension, expected_count or 0)
        return cls.open(path, dimension, index=index,
                        hnsw_config=hnsw_config, ivfpq_config=ivfpq_config)

    @classmethod
    def open_mmap(cls, path: str, dimension: int, index: IndexType = IndexType.KDTREE) -> Database:
        """Open a read-only database by memory-mapping an existing snapshot file.

        This is a thin wrapper around gv_db_open_mmap(). The returned Database
        instance shares the mapped file; modifications are not persisted.

        Args:
            path: Path to the snapshot file.
            dimension: Vector dimensionality.
            index: Index type to use.

        Returns:
            Database instance backed by memory-mapped file.
        """
        if not path:
            raise ValueError("path must be non-empty")
        c_path = path.encode("utf-8")
        db = lib.gv_db_open_mmap(c_path, dimension, int(index))
        if db == ffi.NULL:
            raise DatabaseOpenError(_reason(f"cannot map {path}"))
        return cls(db, int(lib.gv_database_dimension(db)) or dimension)

    def close(self) -> None:
        """Close the database, waiting for calls in flight on other threads to finish."""
        cv = getattr(self, "_use_cv", None)
        if cv is None:
            return
        own = getattr(self._tls, "depth", 0)
        with cv:
            if self._closed:
                return
            self._closed = True
            while self._in_flight > own:
                cv.wait()
            _close_dependents(self)
            handle, self._db = self._db, ffi.NULL
        if self._owned and handle is not None and handle != ffi.NULL:
            lib.gv_db_close(handle)

    def get_stats(self) -> DBStats:
        """
        Return aggregate runtime statistics for this database.
        """
        stats_c = ffi.new("GV_DBStats *")
        lib.gv_db_get_stats(self._db, stats_c)
        return DBStats(
            total_inserts=int(stats_c.total_inserts),
            total_queries=int(stats_c.total_queries),
            total_range_queries=int(stats_c.total_range_queries),
            total_wal_records=int(stats_c.total_wal_records),
        )

    def save(self, path: str | None = None) -> None:
        """Persist the database to a binary snapshot file.

        Args:
            path: Output path. If None, uses the path from open().
        """
        c_path = path.encode("utf-8") if path is not None else ffi.NULL
        rc = lib.gv_db_save(self._db, c_path)
        if rc != 0:
            raise RuntimeError("gv_db_save failed")

    def set_exact_search_threshold(self, threshold: int) -> None:
        """
        Configure the exact-search fallback threshold.

        When the number of stored vectors is <= threshold, the database may
        use a brute-force exact search path instead of the index (for
        supported index types). A threshold of 0 disables automatic fallback.
        """
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        lib.gv_db_set_exact_search_threshold(self._db, int(threshold))

    def set_force_exact_search(self, enabled: bool) -> None:
        """
        Force or disable exact search regardless of collection size.
        This is mainly intended for testing and benchmarking.
        """
        lib.gv_db_set_force_exact_search(self._db, 1 if enabled else 0)

    def set_cosine_normalized(self, enabled: bool) -> None:
        """
        Enable or disable L2 pre-normalization for subsequently inserted dense vectors.

        When enabled, all new inserts are normalized to unit length. For cosine
        distance, this allows treating similarity as negative dot product.
        """
        lib.gv_db_set_cosine_normalized(self._db, 1 if enabled else 0)

    def _train_index(self, data: Sequence[Sequence[float]], c_func: Any) -> None:
        flat = [item for vec in data for item in vec]
        count = len(data)
        if count == 0:
            raise ValueError("training data empty")
        if len(flat) % count != 0:
            raise ValueError("inconsistent training data")
        if (len(flat) // count) != self.dimension:
            raise ValueError("training vectors must match db dimension")
        buf = ffi.new("float[]", flat)
        rc = c_func(self._db, buf, count, self.dimension)
        if rc != 0:
            raise RuntimeError(f"{c_func.__name__} failed")

    def train_ivfpq(self, data: Sequence[Sequence[float]]) -> None:
        """Train IVF-PQ index with provided vectors (only for IVFPQ index).

        Args:
            data: Training vectors, each must have the same dimension as the database.

        Raises:
            ValueError: If training data is empty or has inconsistent dimensions.
            RuntimeError: If training fails.
        """
        self._train_index(data, lib.gv_db_ivfpq_train)

    def train_ivfflat(self, data: Sequence[Sequence[float]]) -> None:
        """Train IVF-Flat index with provided vectors (only for IVFFLAT index)."""
        self._train_index(data, lib.gv_db_ivfflat_train)

    def train_ivfdisk(self, data: Sequence[Sequence[float]]) -> None:
        """Train IVFDisk centroids (only for IVFDISK index)."""
        self._train_index(data, lib.gv_db_ivfdisk_train)

    def train_ivfsq8(self, data: Sequence[Sequence[float]]) -> None:
        """Train IVF-SQ8 index with provided vectors (only for IVFSQ8 index)."""
        self._train_index(data, lib.gv_db_ivfsq8_train)

    def train_ivfturboquant(self, data: Sequence[Sequence[float]]) -> None:
        """Train IVF-TurboQuant index with provided vectors (only for IVFTURBOQUANT index)."""
        self._train_index(data, lib.gv_db_ivfturboquant_train)

    def train_pq(self, data: Sequence[Sequence[float]]) -> None:
        """Train PQ index with provided vectors (only for PQ index)."""
        self._train_index(data, lib.gv_db_pq_train)

    def start_background_compaction(self) -> None:
        """
        Start background compaction thread.

        The compaction thread periodically:
        - Removes deleted vectors from storage
        - Rebuilds indexes to remove gaps
        - Compacts WAL when it grows too large
        """
        rc = lib.gv_db_start_background_compaction(self._db)
        if rc != 0:
            raise RuntimeError("gv_db_start_background_compaction failed")

    def stop_background_compaction(self) -> None:
        """
        Stop background compaction thread gracefully.
        """
        lib.gv_db_stop_background_compaction(self._db)

    def compact(self) -> None:
        """
        Manually trigger compaction (runs synchronously).

        This performs the same compaction operations as the background thread
        but runs synchronously in the current thread.
        """
        rc = lib.gv_db_compact(self._db)
        if rc != 0:
            raise RuntimeError("gv_db_compact failed")

    def set_compaction_interval(self, interval_sec: int) -> None:
        """
        Set compaction interval in seconds.

        Args:
            interval_sec: Compaction interval in seconds (default: 300).
        """
        if interval_sec < 0:
            raise ValueError("interval_sec must be non-negative")
        lib.gv_db_set_compaction_interval(self._db, int(interval_sec))

    def set_wal_compaction_threshold(self, threshold_bytes: int) -> None:
        """
        Set WAL compaction threshold in bytes.

        Args:
            threshold_bytes: WAL size threshold for compaction (default: 10MB).
        """
        if threshold_bytes < 0:
            raise ValueError("threshold_bytes must be non-negative")
        lib.gv_db_set_wal_compaction_threshold(self._db, int(threshold_bytes))

    def set_deleted_ratio_threshold(self, ratio: float) -> None:
        """
        Set deleted vector ratio threshold for triggering compaction.

        Compaction is triggered when the ratio of deleted vectors exceeds this threshold.

        Args:
            ratio: Threshold ratio (0.0 to 1.0, default: 0.1).
        """
        if ratio < 0.0 or ratio > 1.0:
            raise ValueError("ratio must be between 0.0 and 1.0")
        lib.gv_db_set_deleted_ratio_threshold(self._db, float(ratio))

    def set_resource_limits(
        self,
        max_memory_bytes: int | None = None,
        max_vectors: int | None = None,
        max_concurrent_operations: int | None = None,
    ) -> None:
        """
        Set resource limits for the database.

        Args:
            max_memory_bytes: Maximum memory usage in bytes (0 or None = unlimited).
            max_vectors: Maximum number of vectors (0 or None = unlimited).
            max_concurrent_operations: Maximum concurrent operations (0 or None = unlimited).
        """
        limits = ffi.new("GV_ResourceLimits *")
        limits.max_memory_bytes = max_memory_bytes if max_memory_bytes is not None else 0
        limits.max_vectors = max_vectors if max_vectors is not None else 0
        limits.max_concurrent_operations = max_concurrent_operations if max_concurrent_operations is not None else 0

        rc = lib.gv_db_set_resource_limits(self._db, limits)
        if rc != 0:
            raise RuntimeError("gv_db_set_resource_limits failed")

    def get_resource_limits(self) -> dict[str, int]:
        """
        Get current resource limits.

        Returns:
            Dictionary with 'max_memory_bytes', 'max_vectors', 'max_concurrent_operations'.
        """
        limits = ffi.new("GV_ResourceLimits *")
        lib.gv_db_get_resource_limits(self._db, limits)
        return {
            "max_memory_bytes": limits.max_memory_bytes,
            "max_vectors": limits.max_vectors,
            "max_concurrent_operations": limits.max_concurrent_operations,
        }

    def get_memory_usage(self) -> int:
        """
        Get current estimated memory usage in bytes.

        Returns:
            Current memory usage in bytes.
        """
        return lib.gv_db_get_memory_usage(self._db)

    def get_concurrent_operations(self) -> int:
        """
        Get current number of concurrent operations.

        Returns:
            Current number of concurrent operations.
        """
        return lib.gv_db_get_concurrent_operations(self._db)

    def get_detailed_stats(self) -> dict:
        """
        Get detailed statistics for the database.

        Returns:
            Dictionary containing detailed statistics including:
            - basic_stats: Basic aggregated statistics
            - insert_latency: Insert operation latency histogram
            - search_latency: Search operation latency histogram
            - queries_per_second: Current QPS
            - inserts_per_second: Current IPS
            - memory: Memory usage breakdown
            - recall: Recall metrics for approximate search
            - health_status: Health status (0=healthy, -1=degraded, -2=unhealthy)
            - deleted_vector_count: Number of deleted vectors
            - deleted_ratio: Ratio of deleted vectors
        """
        stats = ffi.new("GV_DetailedStats *")
        rc = lib.gv_db_get_detailed_stats(self._db, stats)
        if rc != 0:
            raise RuntimeError("gv_db_get_detailed_stats failed")

        result = {
            "basic_stats": {
                "total_inserts": stats.basic_stats.total_inserts,
                "total_queries": stats.basic_stats.total_queries,
                "total_range_queries": stats.basic_stats.total_range_queries,
                "total_wal_records": stats.basic_stats.total_wal_records,
            },
            "queries_per_second": stats.queries_per_second,
            "inserts_per_second": stats.inserts_per_second,
            "memory": {
                "soa_storage_bytes": stats.memory.soa_storage_bytes,
                "index_bytes": stats.memory.index_bytes,
                "metadata_index_bytes": stats.memory.metadata_index_bytes,
                "wal_bytes": stats.memory.wal_bytes,
                "total_bytes": stats.memory.total_bytes,
            },
            "recall": {
                "total_queries": stats.recall.total_queries,
                "avg_recall": stats.recall.avg_recall,
                "min_recall": stats.recall.min_recall,
                "max_recall": stats.recall.max_recall,
            },
            "health_status": stats.health_status,
            "deleted_vector_count": stats.deleted_vector_count,
            "deleted_ratio": stats.deleted_ratio,
        }

        for name in ("insert_latency", "search_latency"):
            hist = getattr(stats, name)
            if hist.buckets == ffi.NULL or hist.bucket_count == 0:
                continue
            result[name] = {
                "buckets": [{"count": hist.buckets[i], "boundary_us": hist.bucket_boundaries[i]}
                            for i in range(hist.bucket_count)],
                "total_samples": hist.total_samples,
                "sum_latency_us": hist.sum_latency_us,
            }

        lib.gv_db_free_detailed_stats(stats)
        return result

    def health_check(self) -> int:
        """
        Perform health check on the database.

        Returns:
            0 if healthy, -1 if degraded, -2 if unhealthy.
        """
        return lib.gv_db_health_check(self._db)

    def record_recall(self, recall: float) -> None:
        """
        Record recall for a search operation.

        Args:
            recall: Recall value (0.0 to 1.0).
        """
        if recall < 0.0 or recall > 1.0:
            raise ValueError("recall must be between 0.0 and 1.0")
        lib.gv_db_record_recall(self._db, float(recall))

    def _check_dimension(self, vec: Sequence[float]) -> None:
        _check_dim(vec, self.dimension)

    def add_vector(self, vector: Sequence[float], metadata: dict[str, Any] | None = None,
                   id: str | None = None) -> int:
        """Add a vector and return its slot.

        Args:
            vector: Vector data as a sequence of floats.
            metadata: Optional key-value pairs. Values are stored as text.
            id: Optional string id. Use it with ``get``, ``upsert`` and ``delete``; search hits
                carry it as ``point_id``. Unlike a slot, it survives compaction.

        Raises:
            ValueError: If the dimension is wrong or the vector holds NaN or infinity.
            DuplicateIdError: If the id is already in use.
            GigaVectorError: If insertion fails after retries.
        """
        return self._put(vector, metadata, id, lib.GV_ID_INSERT, "add_vector")

    def _put(self, vector: Sequence[float], metadata: dict[str, Any] | None, id: str | None, mode: int,
             operation: str) -> int:
        """Insert or replace one row, retrying passing failures; returns its slot."""
        self._check_dimension(vector)
        if id is not None and not isinstance(id, str):
            raise TypeError("id must be a string")
        keep: list[Any] = []
        buf = _as_float_buffer(vector)
        keys, values, count = _pairs(metadata, keep)
        item = ffi.new("GV_BatchItem *", {
            "data": buf, "dimension": self.dimension, "keys": keys, "values": values, "n_meta": count})
        ids = ffi.new("const char *[]", [_cstr(id, keep)])
        slot, status = ffi.new("size_t *"), ffi.new("int *")

        def once() -> int:
            lib.gv_last_error_clear()
            if lib.db_add_vectors_by_id(self._db, item, ids, mode, 1, slot, status) == 1:
                return int(slot[0])
            if status[0] != 0:
                raise _row_error(status[0])
            error = GigaVectorError(_reason("the write could not be made durable"))
            error.retryable = False
            raise error

        return call_with_retry(once, self._retry_policy, operation=operation)

    def add_vectors(self, vectors: Iterable[Sequence[float]], metadata: Any = None,
                    ids: Sequence[str | None] | None = None) -> list[int]:
        """Add many vectors in one call and return their slots.

        Args:
            vectors: A 2-D numpy array, or an iterable of vectors.
            metadata: One dict per vector, or a dict of columns, each with one value per vector.
                Columns are the fast form: numpy arrays and lists are read without a Python loop per row.
                None, and NaN in a float column, leave the pair out.
            ids: Optional string ids, one per vector; None adds that row without one.

        Raises:
            ValueError: If a vector has the wrong dimension or holds NaN or infinity (nothing is added).
            BatchError: If rows were refused for another reason, such as an id in use; the rest are added.
        """
        return self._put_many(vectors, metadata, ids, lib.GV_ID_INSERT)

    def upsert_vectors(self, ids: Sequence[str], vectors: Iterable[Sequence[float]],
                       metadata: Any = None) -> list[int]:
        """Insert or replace many rows by id; arguments as for ``add_vectors``."""
        return self._put_many(vectors, metadata, ids, lib.GV_ID_UPSERT)

    def _put_many(self, vectors: Iterable[Sequence[float]], metadata: Any, ids: Any, mode: int) -> list[int]:
        """Columnar insert behind add_vectors and upsert_vectors."""
        columns = metadata or {}
        if metadata is not None and not isinstance(metadata, Mapping):
            rows = [m or {} for m in metadata]
            columns = {k: [m.get(k) for m in rows] for k in dict.fromkeys(k for m in rows for k in m)}
            for name in columns:
                columns[name] = [None if v is None else _metadata_value(v) for v in columns[name]]
            if rows and not columns:
                columns = {}
        keep, schema, batch, count = _columns.batch(vectors, self.dimension, ids, columns)
        if metadata is not None and not isinstance(metadata, Mapping) and len(rows) != count:
            raise ValueError("metadata must have one entry per vector")
        if count == 0:
            return []
        if not _columns.finite(keep.matrix):
            raise InvalidRowError("vectors must not hold NaN or infinity; nothing was added")
        return self._add_batch(schema, batch, b"", _columns.ID_COLUMN if ids is not None else None, mode)

    def _add_batch(self, schema: CData, batch: CData, vector_column: bytes, id_column: bytes | None,
                   mode: int) -> list[int]:
        """Hand one record batch to C; raises BatchError unless every row was added."""
        count = int(batch.length)
        slots, statuses = ffi.new("size_t[]", count or 1), ffi.new("int[]", count or 1)
        lib.gv_last_error_clear()
        added = lib.db_add_arrow(self._db, schema, batch, vector_column,
                                 ffi.NULL if id_column is None else id_column, mode, slots, statuses)
        if added < 0:
            raise GigaVectorError(_reason("adding the batch failed"))
        out = ffi.unpack(slots, count) if count else []
        if added != count:
            codes = ffi.unpack(statuses, count)
            raise BatchError([s if c == 0 else None for s, c in zip(out, codes)], codes)
        return out

    def add_table(self, table: Any, vector_column: str = "vector", id_column: str | None = None,
                  upsert: bool = False) -> int:
        """Add every row of a table, thousands per call, without a Python loop per row.

        Args:
            table: An object that exports Arrow data (a pyarrow or polars table, a duckdb result, a
                pandas DataFrame with pyarrow installed), or a dict of columns.
            vector_column: Column of vectors: lists of float32 or float64, or a 2-D numpy array in a dict.
            id_column: Column of ids. Defaults to ``"id"`` when there is one.
            upsert: Replace rows whose id is in use instead of refusing the new ones.

        Every other column becomes metadata under its own name; nulls are left out.

        Returns:
            Number of rows added.

        Raises:
            GigaVectorError: If a column has a type that cannot be stored; it is named in the message.
            BatchError: If rows of a record batch were refused; the rest of that batch and the
                batches before it are added.
        """
        mode = lib.GV_ID_UPSERT if upsert else lib.GV_ID_INSERT
        if isinstance(table, Mapping):
            columns = dict(table)
            if vector_column not in columns:
                raise ValueError(f"no column {vector_column!r}")
            vectors = columns.pop(vector_column)
            ids = columns.pop(id_column if id_column is not None else "id", None)
            if id_column is not None and ids is None:
                raise ValueError(f"no column {id_column!r}")
            return len(self._put_many(vectors, columns, ids, mode))
        total = 0
        for schema, batch in _columns.arrow_batches(table):
            ids = id_column if id_column is not None or "id" not in _columns.column_names(schema) else "id"
            total += len(self._add_batch(schema, batch, vector_column.encode(), ids.encode() if ids else None, mode))
        return total

    def add_vectors_batch(
        self,
        vectors: Sequence[Sequence[float]],
        metadata: Sequence[dict[str, str] | None] | None = None,
        ids: Sequence[str | None] | None = None,
    ) -> list[tuple[int | None, int]]:
        """Insert vectors with per-item metadata, reporting each item's outcome.

        Bad items (wrong dimension, NaN/Inf, limits reached) are skipped and the
        rest of the batch is still applied, with one WAL fsync for the whole batch.

        Args:
            vectors: Vectors to insert.
            metadata: Optional per-vector metadata dicts, parallel to ``vectors``.
            ids: Optional string ids, parallel to ``vectors``.

        Returns:
            One ``(index, status)`` per vector: ``index`` is the assigned slot, or
            None when ``status`` is non-zero (-1 invalid, -2 non-finite,
            -3 resource limit, -4 insert or WAL failure, -5 id in use).

        Raises:
            ValueError: If ``metadata`` or ``ids`` is not parallel to ``vectors``.
            GigaVectorError: On a fatal error (e.g. the batch WAL fsync failed).
        """
        vectors = list(vectors)
        n = len(vectors)
        if metadata is not None and len(metadata) != n:
            raise ValueError("metadata must have one entry per vector")
        if ids is not None and len(ids) != n:
            raise ValueError("ids must have one entry per vector")
        if n == 0:
            return []
        items = ffi.new("GV_BatchItem[]", n)
        keep: list[Any] = []
        for i, vec in enumerate(vectors):
            buf = _as_float_buffer(vec)
            keep.append(buf)
            items[i].data = buf
            items[i].dimension = len(buf)
            items[i].keys, items[i].values, items[i].n_meta = _pairs(metadata[i] if metadata else None, keep)
        c_ids = ffi.new("const char *[]", [_cstr(i, keep) for i in ids] if ids is not None else n)
        out_indices = ffi.new("size_t[]", n)
        out_status = ffi.new("int[]", n)
        lib.gv_last_error_clear()
        rc = lib.db_add_vectors_by_id(self._db, items, c_ids, lib.GV_ID_INSERT, n, out_indices, out_status)
        if rc < 0:
            raise GigaVectorError(_reason("adding the batch failed"))
        return [
            (int(out_indices[i]) if out_status[i] == 0 else None, int(out_status[i]))
            for i in range(n)
        ]

    def get(self, key: str | int) -> Record | None:
        """Read one row by string id or slot; None when there is no such live row.

        Raises:
            GigaVectorError: If the index type keeps no rows to read back (IVFPQ, IVFFLAT, IVFSQ8,
                IVFTURBOQUANT, PQ and SPARSE).
        """
        out = ffi.new("float[]", self.dimension)
        meta = ffi.new("GV_Metadata **")
        slot = ffi.new("size_t *", key if isinstance(key, int) else 0)
        if isinstance(key, int):
            rc = lib.db_get_vector_copy(self._db, key, out, self.dimension, meta)
            if rc == -1 and key < self.count:
                rc = -4
        else:
            rc = lib.db_get_by_id(self._db, key.encode(), out, self.dimension, meta, slot)
        if rc == -4:
            raise GigaVectorError("this index type keeps no rows to read back; use HNSW, FLAT, IVFDISK, "
                                  "DISKANN, RABITQ, LSH or KDTREE")
        if rc == -3:
            raise GigaVectorError("out of memory")
        if rc != 0:
            return None
        try:
            metadata = _metadata_to_dict(meta[0])
        finally:
            lib.metadata_free(meta[0])
        return Record(id=metadata.get(_ID_KEY), vector=ffi.unpack(out, self.dimension), metadata=metadata,
                      index=int(slot[0]))

    def replace_rows(self, source: Database) -> int:
        """Replace every row with the live rows of ``source``: vectors, ids and metadata.

        The new rows go in before the old ones are deleted, so a failure keeps the old ones. Slots
        change. Both index types must keep rows to read back (see ``get``).

        Returns:
            Number of rows copied.
        """
        lib.gv_last_error_clear()
        n = lib.db_replace_rows(self._db, source._db)
        if n < 0:
            raise GigaVectorError(_reason("replacing the rows failed"))
        return int(n)

    def delete(self, key: str | int) -> bool:
        """Delete one row by string id or slot; False when there is no such live row."""
        if isinstance(key, str):
            return lib.db_delete_by_id(self._db, key.encode()) == 0
        return lib.gv_db_delete_vector_by_index(self._db, key) == 0

    def delete_vector(self, vector_index: int | str) -> None:
        """Delete a vector by its slot (0-based insertion order) or string id.

        Raises:
            RuntimeError: If there is no such row or deletion fails.
        """
        lib.gv_last_error_clear()
        if not self.delete(vector_index):
            raise GigaVectorError(_reason(f"no row {vector_index!r} was deleted"))

    def _update(self, key: int | str, vector: Sequence[float] | None, metadata: dict[str, Any] | None) -> None:
        """Change the vector and merge the metadata of one existing row."""
        keep: list[Any] = []
        keys, values, count = _pairs(metadata, keep)
        buf = ffi.NULL
        if vector is not None:
            self._check_dimension(vector)
            buf = _as_float_buffer(vector)
        lib.gv_last_error_clear()
        if isinstance(key, str):
            rc = lib.db_update_by_id(self._db, key.encode(), buf, self.dimension, keys, values, count)
        elif vector is None:
            rc = lib.gv_db_update_vector_metadata(self._db, key, keys, values, count)
        else:
            rc = lib.gv_db_update_vector(self._db, key, buf, self.dimension)
        if rc != 0:
            raise GigaVectorError(_reason(f"row {key!r} was not updated (absent, or the new values were refused)"))

    def update_vector(self, vector_index: int | str, new_data: Sequence[float]) -> None:
        """Replace the vector of the row at a slot or with a string id, keeping its metadata.

        Raises:
            ValueError: If vector dimension doesn't match database dimension.
            RuntimeError: If update fails.
        """
        self._update(vector_index, new_data, None)

    def update_metadata(self, vector_index: int | str, metadata: dict[str, Any]) -> None:
        """Merge metadata pairs into the row at a slot or with a string id.

        Raises:
            RuntimeError: If update fails.
        """
        if metadata:
            self._update(vector_index, None, metadata)

    def search(self, query: Sequence[float], k: int, distance: DistanceType = DistanceType.EUCLIDEAN,
               filter_metadata: tuple[str, str] | None = None) -> list[SearchHit]:
        self._check_dimension(query)
        qbuf = _as_float_buffer(query)
        results = ffi.new("GV_SearchResult[]", k)
        if filter_metadata:
            key, value = filter_metadata
            n = lib.gv_db_search_filtered(self._db, qbuf, k, results, int(distance), key.encode(), _metadata_value(value))
        else:
            n = lib.gv_db_search(self._db, qbuf, k, results, int(distance))
        if n < 0:
            raise RuntimeError("gv_db_search failed")
        return self._build_hits(results, n)

    def enable_text_search(self, field: str, config: FTConfig | None = None) -> None:
        """Index metadata ``field`` of every present and future row for :meth:`search_text`.

        The index follows inserts, updates, deletes and compaction and is stored next to the database.
        One field per database; enabling another replaces it.
        """
        lib.gv_last_error_clear()
        if lib.db_text_enable(self._db, field.encode(), _ft_config(config)) != 0:
            raise GigaVectorError(_reason(f"text search on {field!r} could not be enabled"))

    def disable_text_search(self) -> None:
        """Drop the text index; raises GigaVectorError when there is none."""
        lib.gv_last_error_clear()
        if lib.db_text_disable(self._db) != 0:
            raise GigaVectorError(_reason("the text index could not be dropped"))

    @property
    def text_field(self) -> str | None:
        """The metadata field :meth:`search_text` looks at, or None when text search is off."""
        out = ffi.new("char[]", 4096)
        return ffi.string(out).decode() if lib.db_text_field(self._db, out, 4096) >= 0 else None

    def search_text(self, query: str, k: int = 10, *, phrase: bool = False, prefix: str = "off",
                    fuzzy: int | str = 0, where: str | dict | None = None) -> list[TextHit]:
        """Best rows for ``query`` by BM25 score.

        Args:
            phrase: Only rows that hold the words next to each other, in order.
            prefix: ``"last"`` also matches words the last one begins, ``"star"`` those of words ending in ``*``.
            fuzzy: Typing errors a word may have: 0, 1, 2 or ``"auto"``.
            where: Filter expression or dict; only rows that match it are ranked.
        """
        opts, expr = _text_options(prefix, fuzzy), _filter_text(where) if where else ffi.NULL
        run = lib.db_text_search_phrase if phrase else lib.db_text_search
        found = ffi.new("GV_FTResult[]", k)

        def search() -> list[tuple]:
            n = run(self._db, query.encode(), k, opts, expr, found)
            if n < 0:
                raise GigaVectorError(_reason("text search failed"))
            rows = [(int(found[i].doc_id), float(found[i].score), None, None) for i in range(n)]
            lib.gv_ft_free_results(found, n)
            return rows

        return self._text_hits(search)

    def search_hybrid(self, vector: Sequence[float], text: str, k: int = 10, *, config: HybridConfig | None = None,
                      prefix: str = "off", fuzzy: int | str = 0, where: str | dict | None = None) -> list[TextHit]:
        """Best rows by vector and text together; needs :meth:`enable_text_search`.

        Without ``config`` the two rankings are merged by weighted reciprocal rank with Euclidean distance. The
        other arguments are those of :meth:`search_text`; ``where`` applies to both sides.
        """
        self._check_dimension(vector)
        config = config or HybridConfig(FusionType.WEIGHTED_RRF, 1.0, 1.0, distance_type=DistanceType.EUCLIDEAN)
        opts, expr = _text_options(prefix, fuzzy), _filter_text(where) if where else ffi.NULL
        lib.gv_last_error_clear()
        searcher = lib.gv_hybrid_create(self._db, ffi.NULL, _hybrid_config(config))
        if searcher == ffi.NULL:
            raise GigaVectorError(_reason("hybrid search needs enable_text_search() first"))
        found, qbuf = ffi.new("GV_HybridResult[]", k), _as_float_buffer(vector)

        def search() -> list[tuple]:
            n = lib.hybrid_search_opts(searcher, qbuf, text.encode(), k, opts, expr, found, ffi.NULL)
            if n < 0:
                raise GigaVectorError(_reason("hybrid search failed"))
            return [(int(r.vector_index), float(r.combined_score), float(r.vector_score) if r.vector_rank else None,
                     float(r.text_score) if r.text_rank else None) for r in (found[i] for i in range(n))]

        try:
            return self._text_hits(search)
        finally:
            lib.gv_hybrid_destroy(searcher)

    def _text_hits(self, search: Callable[[], list[tuple]]) -> list[TextHit]:
        """Run ``search`` and read its rows, again when a compaction renumbered them in between."""
        lib.gv_last_error_clear()
        for _ in range(8):
            epoch = lib.db_compaction_epoch(self._db)
            rows = [(self.get(hit[0]), hit) for hit in search()]
            if lib.db_compaction_epoch(self._db) == epoch:
                break
        return [TextHit(hit[0], row.id, hit[1], row.metadata, hit[2], hit[3]) for row, hit in rows if row is not None]

    def highlight(self, key: str | int, query: str, *, pre_tag: str = "<em>", post_tag: str = "</em>",
                  max_length: int = 160, escape_html: bool = False, prefix: str = "off",
                  fuzzy: int | str = 0) -> str | None:
        """The passage of row ``key`` that matches ``query`` best, with its words marked; None without text."""
        row = self.get(key)
        if row is None:
            return None
        pre, post = ffi.new("char[]", pre_tag.encode()), ffi.new("char[]", post_tag.encode())
        marks = ffi.new("GV_TextHighlightOptions *", {"pre_tag": pre, "post_tag": post, "max_length": max_length,
                                                      "escape_html": int(escape_html)})
        text = lib.db_text_highlight(self._db, row.index, query.encode(), _text_options(prefix, fuzzy), marks)
        if text == ffi.NULL:
            return None
        try:
            return ffi.string(text).decode("utf-8", "replace")
        finally:
            lib.text_highlight_free(text)

    def _build_hits(self, results: CData, n: int) -> list[SearchHit]:
        """Copy a ``GV_SearchResult[n]`` into SearchHits, then free the results."""
        out: list[SearchHit] = []
        for i in range(n):
            res = results[i]
            if res.is_sparse and res.sparse_vector != ffi.NULL:
                vec = _copy_sparse_vector(res.sparse_vector, self.dimension)
            elif not res.is_sparse and res.vector != ffi.NULL:
                vec = _copy_vector(res.vector)
            else:
                continue
            out.append(SearchHit(distance=float(res.distance), vector=vec, id=int(res.id)))
        lib.gv_search_results_free(results, n)
        return out


    def ab_test_start(self, name: str, index_b: "IndexType" = None, split: float = 0.5) -> None:
        """Start an A/B test: shadow a second index type behind a traffic split.

        Args:
            name: Descriptive test name (truncated to 63 chars).
            index_b: Shadow index type (defaults to the primary's type).
            split: Fraction of queries routed to the shadow, in [0, 1].

        Raises:
            RuntimeError: If a test is already running or start fails.
        """
        type_b = int(index_b) if index_b is not None else int(lib.gv_database_index_type(self._db))
        rc = lib.gv_db_ab_test_start(self._db, name.encode(), type_b, float(split))
        if rc != 0:
            raise RuntimeError("gv_db_ab_test_start failed (already running?)")

    def ab_test_search(self, query: Sequence[float], k: int,
                       distance: "DistanceType" = None) -> list[SearchHit]:
        """Run a search routed through the active A/B test (falls back to the
        primary index when no test is running)."""
        if distance is None:
            distance = DistanceType.EUCLIDEAN
        self._check_dimension(query)
        qbuf = ffi.new("float[]", list(query))
        results = ffi.new("GV_SearchResult[]", k)
        n = lib.gv_db_ab_test_search(self._db, qbuf, k, results, int(distance))
        if n < 0:
            raise RuntimeError("gv_db_ab_test_search failed")
        return self._build_hits(results, n)

    def ab_test_report(self) -> str:
        """Return the active A/B test's JSON report, or ``""`` if none is active."""
        buf = ffi.new("char[]", 1024)
        rc = lib.gv_db_ab_test_report(self._db, buf, 1024)
        return ffi.string(buf).decode() if rc == 0 else ""

    def ab_test_stop(self) -> None:
        """Stop the active A/B test and free its shadow index (no-op if none)."""
        lib.gv_db_ab_test_stop(self._db)


    def warmup(self) -> None:
        """Prefetch the backing data/WAL into the OS page cache to avoid cold-start latency."""
        lib.gv_db_warmup(self._db)

    def evaluate_recall(self, queries: Sequence[Sequence[float]], k: int = 10,
                        distance: DistanceType = DistanceType.EUCLIDEAN) -> float:
        """Mean recall@k of ANN search vs exact ground truth over the stored vectors."""
        nq = len(queries)
        if nq == 0:
            return 0.0
        buf = _float_rows(queries, self.dimension)
        return float(lib.gv_db_evaluate_recall(self._db, buf, nq, self.dimension, k, int(distance)))

    def import_csv(self, path: str, delimiter: str = ",", has_header: bool = False,
                   id_column: int = -1) -> ImportReport:
        """Add the rows of a CSV file; ``id_column`` holds string ids, and a repeated id replaces its row.

        Raises GigaVectorError if the file cannot be read, and warns when rows were malformed.
        """
        report = ffi.new("GV_ImportReport *")
        lib.gv_last_error_clear()
        rc = lib.gv_db_import_csv(self._db, path.encode(), delimiter.encode()[0:1] or b",",
                                  1 if has_header else 0, id_column, report)
        return self._import_report(path, rc, report)

    def _import_report(self, path: str, rc: int, report: CData) -> ImportReport:
        """Turn a C import result into a report, an exception or a warning."""
        if rc != 0:
            raise GigaVectorError(_reason(f"importing {path!r} failed"))
        out = ImportReport._of(report)
        if out.errors:
            warnings.warn(f"{out.errors} rows of {path!r} were malformed or refused, {out.imported} were imported",
                          RuntimeWarning, stacklevel=4)
        return out

    def import_jsonl(self, path: str) -> ImportReport:
        """Add the rows of a JSONL file, one ``{"vector": [...], "id": ..., "metadata": {...}}`` per line.

        A repeated id replaces its row. Metadata numbers, booleans and nested values are kept as text;
        null is left out. Raises GigaVectorError if the file cannot be read, and warns when rows were malformed.
        """
        report = ffi.new("GV_ImportReport *")
        lib.gv_last_error_clear()
        return self._import_report(path, lib.gv_db_import_jsonl(self._db, path.encode(), report), report)

    def begin(self) -> "DBTransaction":
        """Begin an MVCC transaction (snapshot isolation) over this database."""
        handle = lib.gv_db_begin(self._db)
        if handle == ffi.NULL:
            raise RuntimeError("gv_db_begin failed")
        return DBTransaction(self, handle)

    def txn_gc(self, safe_below: int) -> int:
        """Reclaim MVCC tombstones with delete-version < safe_below. Returns count reclaimed."""
        return int(lib.gv_db_txn_gc(self._db, safe_below))

    def search_with_filter_expr(self, query: Sequence[float], k: int,
                                distance: DistanceType = DistanceType.EUCLIDEAN,
                                filter_expr: str | None = None) -> list[SearchHit]:
        """
        Advanced search with a metadata filter expression.

        The filter expression supports logical operators (AND, OR, NOT),
        comparison operators (==, !=, >, >=, <, <=) on numeric or string
        metadata, and string matching (CONTAINS, PREFIX).

        Example:
            db.search_with_filter_expr(
                [0.1] * 128,
                k=10,
                distance=DistanceType.EUCLIDEAN,
                filter_expr='category == "A" AND score >= 0.5'
            )
        """
        if filter_expr is None:
            raise ValueError("filter_expr must be provided")
        self._check_dimension(query)
        qbuf = ffi.new("float[]", list(query))
        results = ffi.new("GV_SearchResult[]", k)
        n = lib.gv_db_search_with_filter_expr(self._db, qbuf, k, results, int(distance), _filter_text(filter_expr))
        if n < 0:
            raise RuntimeError("gv_db_search_with_filter_expr failed")
        return self._build_hits(results, n)

    def add_sparse_vector(self, indices: Sequence[int], values: Sequence[float],
                          metadata: dict[str, str] | None = None) -> None:
        if self._db is None or self._closed:
            raise RuntimeError("database is closed")
        if len(indices) != len(values):
            raise ValueError("indices and values must have same length")
        nnz = len(indices)
        idx_buf = ffi.new("uint32_t[]", [int(i) for i in indices])
        val_buf = ffi.new("float[]", [float(v) for v in values])
        key = None
        val = None
        if metadata:
            if len(metadata) != 1:
                raise ValueError("only one metadata key/value supported in this helper")
            key, val = next(iter(metadata.items()))
        rc = lib.gv_db_add_sparse_vector(self._db, idx_buf, val_buf, nnz, self.dimension,
                                         key.encode() if key else ffi.NULL,
                                         val.encode() if val else ffi.NULL)
        if rc != 0:
            raise RuntimeError("gv_db_add_sparse_vector failed")

    def search_sparse(self, indices: Sequence[int], values: Sequence[float], k: int,
                      distance: DistanceType = DistanceType.DOT_PRODUCT) -> list[SearchHit]:
        if len(indices) != len(values):
            raise ValueError("indices and values must have same length")
        nnz = len(indices)
        idx_buf = ffi.new("uint32_t[]", [int(i) for i in indices])
        val_buf = ffi.new("float[]", [float(v) for v in values])
        results = ffi.new("GV_SearchResult[]", k)
        n = lib.gv_db_search_sparse(self._db, idx_buf, val_buf, nnz, k, results, int(distance))
        if n < 0:
            raise RuntimeError("gv_db_search_sparse failed")
        out: list[SearchHit] = []
        try:
            for i in range(n):
                res = results[i]
                if res.sparse_vector != ffi.NULL:
                    out.append(SearchHit(distance=float(res.distance),
                                         vector=_copy_sparse_vector(res.sparse_vector, self.dimension), id=int(res.id)))
        finally:
            if n > 0:
                lib.gv_search_results_free(results, n)
        return out

    def range_search(self, query: Sequence[float], radius: float, max_results: int = 1000,
                     distance: DistanceType = DistanceType.EUCLIDEAN,
                     filter_metadata: tuple[str, str] | None = None) -> list[SearchHit]:
        """
        Range search: find all vectors within a distance threshold.
        
        Args:
            query: Query vector.
            radius: Maximum distance threshold (inclusive).
            max_results: Maximum number of results to return.
            distance: Distance metric to use.
            filter_metadata: Optional (key, value) tuple for metadata filtering.
        
        Returns:
            List of search hits within the radius.
        """
        self._check_dimension(query)
        if radius < 0.0:
            raise ValueError("radius must be non-negative")
        if max_results <= 0:
            raise ValueError("max_results must be positive")
        
        qbuf = ffi.new("float[]", list(query))
        results = ffi.new("GV_SearchResult[]", max_results)
        if filter_metadata:
            key, value = filter_metadata
            n = lib.gv_db_range_search_filtered(self._db, qbuf, radius, results, max_results,
                                                int(distance), key.encode(), value.encode())
        else:
            n = lib.gv_db_range_search(self._db, qbuf, radius, results, max_results, int(distance))
        if n < 0:
            raise RuntimeError("gv_db_range_search failed")
        return self._build_hits(results, n)

    def search_batch(self, queries: Iterable[Sequence[float]], k: int,
                     distance: DistanceType = DistanceType.EUCLIDEAN) -> list[list[SearchHit]]:
        queries_list = list(queries)
        if not queries_list:
            return []
        for q in queries_list:
            self._check_dimension(q)
        flat = [item for q in queries_list for item in q]
        qbuf = ffi.new("float[]", flat)
        results = ffi.new("GV_SearchResult[]", len(queries_list) * k)
        n = lib.gv_db_search_batch(self._db, qbuf, len(queries_list), k, results, int(distance))
        if n < 0:
            raise RuntimeError("gv_db_search_batch failed")
        out: list[list[SearchHit]] = []
        for qi in range(len(queries_list)):
            hits = []
            for hi in range(k):
                idx = qi * k + hi
                if idx >= n:
                    break
                res = results[idx]
                if res.vector != ffi.NULL:
                    hits.append(SearchHit(distance=float(res.distance), vector=_copy_vector(res.vector), id=int(res.id)))
            out.append(hits)
        lib.gv_search_results_free(results, n)
        return out

    def search_ivfpq_opts(self, query: Sequence[float], k: int,
                          distance: DistanceType = DistanceType.EUCLIDEAN,
                          nprobe_override: int | None = None, rerank_top: int | None = None) -> list[SearchHit]:
        self._check_dimension(query)
        qbuf = ffi.new("float[]", list(query))
        results = ffi.new("GV_SearchResult[]", k)
        nprobe = nprobe_override if nprobe_override is not None else 4
        rerank = rerank_top if rerank_top is not None else 32
        n = lib.gv_db_search_ivfpq_opts(self._db, qbuf, k, results, int(distance), nprobe, rerank)
        if n < 0:
            raise RuntimeError("gv_db_search_ivfpq_opts failed")
        return self._build_hits(results, n)

    def record_latency(self, latency_us: int, is_insert: bool) -> None:
        """Record operation latency for monitoring.

        Args:
            latency_us: Latency in microseconds.
            is_insert: True for insert operations, False for search operations.
        """
        lib.gv_db_record_latency(self._db, latency_us, 1 if is_insert else 0)

    @property
    def count(self) -> int:
        """Number of storage slots, including deleted vectors (valid indexes are below this)."""
        return int(lib.gv_database_count(self._db))

    @property
    def index_type(self) -> IndexType:
        """Index type of the database."""
        return IndexType(int(lib.gv_database_index_type(self._db)))

    @property
    def keeps_rows(self) -> bool:
        """True when rows can be read back with ``get``; IVFPQ, IVFFLAT, IVFSQ8, IVFTURBOQUANT, PQ and SPARSE cannot."""
        return self.index_type not in _ROWLESS

    @property
    def live_count(self) -> int:
        """Number of vectors that have not been deleted."""
        return int(lib.gv_database_live_count(self._db))

    def is_deleted(self, index: int) -> bool:
        """True if slot @p index held a vector that has since been deleted."""
        return lib.gv_database_is_deleted(self._db, index) == 1

    def get_dimension(self) -> int:
        """Get the dimension of vectors in the database."""
        return int(lib.gv_database_dimension(self._db))

    def get_vector(self, index: int) -> list[float] | None:
        """Get a vector by its index.

        Args:
            index: Vector index (0-based insertion order).

        Returns:
            Vector data as list of floats, or None if index is invalid.
        """
        ptr = lib.gv_database_get_vector(self._db, index)
        if ptr == ffi.NULL:
            return None
        return [ptr[i] for i in range(self.dimension)]

    def upsert(self, vector_index: int | str, vector: Sequence[float],
               metadata: dict[str, Any] | None = None) -> int:
        """Insert or replace a row and return its slot.

        Args:
            vector_index: A string id: the row is added, or replaced as a whole (vector and metadata)
                when the id is in use; if the new row is refused the old one stays. Or a slot: updated
                in place with the metadata merged in, or added when it equals ``count``.
            vector: Vector data.
            metadata: Optional metadata dictionary.
        """
        if isinstance(vector_index, str):
            return self._put(vector, metadata, vector_index, lib.GV_ID_UPSERT, "upsert")
        self._check_dimension(vector)
        keep: list[Any] = []
        buf = _as_float_buffer(vector)
        keys, values, count = _pairs(metadata, keep)
        lib.gv_last_error_clear()
        if count:
            rc = lib.gv_db_upsert_with_metadata(self._db, vector_index, buf, self.dimension, keys, values, count)
        else:
            rc = lib.gv_db_upsert(self._db, vector_index, buf, self.dimension)
        if rc != 0:
            raise GigaVectorError(_reason(f"upsert at slot {vector_index} failed"))
        return vector_index

    def delete_vectors(self, indices: Sequence[int]) -> int:
        """Delete multiple vectors by their indices.

        Args:
            indices: Sequence of vector indices to delete.

        Returns:
            Number of vectors successfully deleted.
        """
        if not indices:
            return 0
        buf = ffi.new("size_t[]", [int(i) for i in indices])
        n = lib.gv_db_delete_vectors(self._db, buf, len(indices))
        if n < 0:
            raise RuntimeError("gv_db_delete_vectors failed")
        return int(n)

    def scroll(self, offset: int = 0, limit: int = 100) -> list[ScrollEntry]:
        """Scroll through vectors with offset-based pagination.

        Args:
            offset: Starting position (skips non-deleted vectors).
            limit: Maximum number of results.

        Returns:
            List of ScrollEntry objects.
        """
        results = ffi.new("GV_ScrollResult[]", limit)
        n = lib.gv_db_scroll(self._db, offset, limit, results)
        if n < 0:
            raise RuntimeError("gv_db_scroll failed")
        out: list[ScrollEntry] = []
        for i in range(n):
            r = results[i]
            data = [r.data[d] for d in range(r.dimension)] if r.data != ffi.NULL else []
            meta = _metadata_to_dict(r.metadata)
            out.append(ScrollEntry(index=int(r.index), data=data, metadata=meta))
        return out

    def search_with_params(self, query: Sequence[float], k: int,
                           distance: DistanceType = DistanceType.EUCLIDEAN,
                           params: SearchParams | None = None) -> list[SearchHit]:
        """Search with per-query parameter overrides.

        Args:
            query: Query vector.
            k: Number of nearest neighbors.
            distance: Distance metric.
            params: Optional parameter overrides (ef_search, nprobe, rerank_top).

        Returns:
            List of search hits.
        """
        self._check_dimension(query)
        qbuf = ffi.new("float[]", list(query))
        results = ffi.new("GV_SearchResult[]", k)
        if params is not None:
            p = ffi.new("GV_SearchParams *", {
                "ef_search": params.ef_search,
                "nprobe": params.nprobe,
                "rerank_top": params.rerank_top,
            })
            n = lib.gv_db_search_with_params(self._db, qbuf, k, results, int(distance), p)
        else:
            n = lib.gv_db_search_with_params(self._db, qbuf, k, results, int(distance), ffi.NULL)
        if n < 0:
            raise RuntimeError("gv_db_search_with_params failed")
        return self._build_hits(results, n)

    def export_json(self, filepath: str) -> int:
        """Export database to NDJSON file.

        Args:
            filepath: Output file path.

        Returns:
            Number of vectors exported.
        """
        n = lib.gv_db_export_json(self._db, filepath.encode())
        if n < 0:
            raise RuntimeError("gv_db_export_json failed")
        return int(n)

    def import_json(self, filepath: str) -> int:
        """Import vectors from NDJSON file.

        Args:
            filepath: Input file path.

        Returns:
            Number of vectors imported.
        """
        n = lib.gv_db_import_json(self._db, filepath.encode())
        if n < 0:
            raise RuntimeError("gv_db_import_json failed")
        return int(n)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_DB_UNGUARDED = frozenset({"close", "borrow", "open", "open_auto", "open_mmap"})


def _db_guarded(fn: Callable) -> Callable:
    """Wrap a Database method so it fails once closed and close() waits for it to return."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        cv = self._use_cv
        with cv:
            if self._closed:
                raise RuntimeError("database is closed")
            self._in_flight += 1
        tls = self._tls
        tls.depth = getattr(tls, "depth", 0) + 1
        try:
            return fn(self, *args, **kwargs)
        finally:
            tls.depth -= 1
            with cv:
                self._in_flight -= 1
                if self._in_flight == 0 or self._closed:
                    cv.notify_all()
    return wrapper


def _with_db(fn: Callable) -> Callable:
    """Wrap a method of an object bound to ``self._db`` so the database stays open while it runs."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        return self._db._hold(fn, self, *args, **kwargs)
    return wrapper


def _guard_database_methods(cls: type) -> None:
    for name, attr in list(vars(cls).items()):
        if name in _DB_UNGUARDED or name.startswith("_"):
            continue
        if isinstance(attr, property) and attr.fget is not None:
            setattr(cls, name, property(_db_guarded(attr.fget), attr.fset, attr.fdel, attr.__doc__))
        elif callable(attr) and not isinstance(attr, (classmethod, staticmethod, type)):
            setattr(cls, name, _db_guarded(attr))


_guard_database_methods(Database)
Database._hold = _db_guarded(lambda _self, fn, *args, **kwargs: fn(*args, **kwargs))


class LLMError(IntEnum):
    SUCCESS = 0
    NULL_POINTER = -1
    INVALID_CONFIG = -2
    INVALID_API_KEY = -3
    INVALID_URL = -4
    MEMORY_ALLOCATION = -5
    CURL_INIT = -6
    NETWORK = -7
    TIMEOUT = -8
    RESPONSE_TOO_LARGE = -9
    PARSE_FAILED = -10
    INVALID_RESPONSE = -11
    CUSTOM_URL_REQUIRED = -12


class LLMProvider(IntEnum):
    OPENAI = 0
    ANTHROPIC = 1
    GOOGLE = 2
    CUSTOM = 3


@dataclass
class LLMConfig:
    provider: LLMProvider
    api_key: str
    model: str
    base_url: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout_seconds: int = 30
    custom_prompt: Optional[str] = None
    max_retries: int = 2

    def _to_c_config(self) -> CData:
        c_config = ffi.new("GV_LLMConfig *")
        _refs: list = []
        c_config.provider = int(self.provider)
        _api_key = ffi.new("char[]", self.api_key.encode()); _refs.append(_api_key)
        c_config.api_key = _api_key
        _model = ffi.new("char[]", self.model.encode()); _refs.append(_model)
        c_config.model = _model
        if self.base_url:
            _base_url = ffi.new("char[]", self.base_url.encode()); _refs.append(_base_url)
            c_config.base_url = _base_url
        else:
            c_config.base_url = ffi.NULL
        c_config.temperature = self.temperature
        c_config.max_tokens = self.max_tokens
        c_config.timeout_seconds = self.timeout_seconds
        if self.custom_prompt:
            _prompt = ffi.new("char[]", self.custom_prompt.encode()); _refs.append(_prompt)
            c_config.custom_prompt = _prompt
        else:
            c_config.custom_prompt = ffi.NULL
        return c_config, _refs


@dataclass
class LLMMessage:
    role: str
    content: str

    def _to_c_message(self) -> tuple[CData, CData, CData]:
        c_role = ffi.new("char[]", self.role.encode())
        c_content = ffi.new("char[]", self.content.encode())
        c_msg = ffi.new("GV_LLMMessage *")
        c_msg.role = c_role
        c_msg.content = c_content
        return (c_msg, c_role, c_content)


@dataclass
class LLMResponse:
    content: str
    finish_reason: int
    token_count: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0


class LLM(_Closeable):
    """LLM client for generating responses using various providers."""

    _llm: CData
    _closed: bool

    def __init__(self, config: LLMConfig) -> None:
        c_config, _refs = config._to_c_config()
        self._llm = lib.gv_llm_create(c_config)
        if self._llm == ffi.NULL:
            raise RuntimeError("Failed to create LLM instance. Make sure libcurl is installed and API key is valid.")
        self._closed = False
        self._model = config.model
        self._retry_policy = RetryPolicy(
            max_retries=config.max_retries,
            base_delay=0.5,
            max_delay=8.0,
        )

    def close(self) -> None:
        """Close the LLM client and release resources."""
        if not self._closed and self._llm != ffi.NULL:
            _close_dependents(self)
            lib.gv_llm_destroy(self._llm)
            self._llm = ffi.NULL
            self._closed = True

    def generate_response(
        self,
        messages: Sequence[LLMMessage],
        response_format: Optional[str] = None
    ) -> LLMResponse:
        return call_with_retry(
            lambda: self._generate_response_once(messages, response_format),
            self._retry_policy,
            operation="llm_generate_response",
        )

    def _generate_response_once(
        self,
        messages: Sequence[LLMMessage],
        response_format: Optional[str] = None,
    ) -> LLMResponse:
        if self._closed:
            raise ValueError("LLM instance is closed")

        c_messages = ffi.new("GV_LLMMessage[]", len(messages))
        message_refs = []
        
        for i, msg in enumerate(messages):
            c_msg, c_role, c_content = msg._to_c_message()
            c_messages[i] = c_msg[0]
            message_refs.append((c_msg, c_role, c_content))

        response_format_bytes = response_format.encode() if response_format else ffi.NULL
        c_response = ffi.new("GV_LLMResponse *")

        result = lib.gv_llm_generate_response(
            self._llm, c_messages, len(messages), response_format_bytes, c_response
        )

        del message_refs

        if result != 0:
            error_msg = lib.gv_llm_get_last_error(self._llm)
            error_str = lib.gv_llm_error_string(result)
            lib.gv_llm_response_free(c_response)
            error_detail = ffi.string(error_msg).decode("utf-8") if error_msg != ffi.NULL else error_str.decode("utf-8") if error_str != ffi.NULL else "Unknown error"
            raise RuntimeError(f"Failed to generate LLM response: {error_detail} (code: {result})")

        content = _str(c_response.content)
        response = LLMResponse(
            content=content,
            finish_reason=int(c_response.finish_reason),
            token_count=int(c_response.token_count),
            input_tokens=int(c_response.input_tokens),
            output_tokens=int(c_response.output_tokens),
            cache_read_tokens=int(c_response.cache_read_tokens),
            cache_write_tokens=int(c_response.cache_write_tokens),
            cache_write_5m_tokens=int(c_response.cache_write_5m_tokens),
            cache_write_1h_tokens=int(c_response.cache_write_1h_tokens),
        )

        lib.gv_llm_response_free(c_response)
        return response
    
    def get_last_error(self) -> Optional[str]:
        """Get the last error message from the LLM instance."""
        if self._closed or self._llm == ffi.NULL:
            return None
        error_msg = lib.gv_llm_get_last_error(self._llm)
        if error_msg == ffi.NULL:
            return None
        return ffi.string(error_msg).decode("utf-8")
    
    @staticmethod
    def error_string(error_code: int) -> str:
        """Get human-readable error description for an error code."""
        error_str = lib.gv_llm_error_string(error_code)
        if error_str == ffi.NULL:
            return "Unknown error"
        return ffi.string(error_str).decode("utf-8")


class EmbeddingProvider(IntEnum):
    OPENAI = 0
    HUGGINGFACE = 1
    CUSTOM = 2
    NONE = 3
    GOOGLE = 4


@dataclass
class EmbeddingConfig:
    provider: EmbeddingProvider = EmbeddingProvider.NONE
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    embedding_dimension: int = 0
    batch_size: int = 100
    enable_cache: bool = True
    cache_size: int = 1000
    timeout_seconds: int = 30
    huggingface_model_path: Optional[str] = None

    def _to_c_config(self) -> tuple:
        """Convert to C configuration structure.

        Returns:
            Tuple of (CFFI pointer to GV_EmbeddingConfig, list of refs to keep alive).
        """
        c_config = ffi.new("GV_EmbeddingConfig *")
        _refs: list = []
        c_config.provider = int(self.provider)
        if self.api_key:
            _buf = ffi.new("char[]", self.api_key.encode()); _refs.append(_buf)
            c_config.api_key = _buf
        else:
            c_config.api_key = ffi.NULL
        if self.model:
            _buf = ffi.new("char[]", self.model.encode()); _refs.append(_buf)
            c_config.model = _buf
        else:
            c_config.model = ffi.NULL
        if self.base_url:
            _buf = ffi.new("char[]", self.base_url.encode()); _refs.append(_buf)
            c_config.base_url = _buf
        else:
            c_config.base_url = ffi.NULL
        c_config.embedding_dimension = self.embedding_dimension
        c_config.batch_size = self.batch_size
        c_config.enable_cache = 1 if self.enable_cache else 0
        c_config.cache_size = self.cache_size
        c_config.timeout_seconds = self.timeout_seconds
        if self.huggingface_model_path:
            _buf = ffi.new("char[]", self.huggingface_model_path.encode()); _refs.append(_buf)
            c_config.huggingface_model_path = _buf
        else:
            c_config.huggingface_model_path = ffi.NULL
        return c_config, _refs


class EmbeddingService(_Closeable):
    """Embedding service for generating vector embeddings from text."""

    _service: CData
    _closed: bool

    def __init__(self, config: EmbeddingConfig, retry_policy: Optional[RetryPolicy] = None) -> None:
        c_config, _refs = config._to_c_config()
        self._service = lib.gv_embedding_service_create(c_config)
        if self._service == ffi.NULL:
            raise RuntimeError("Failed to create embedding service")
        self._closed = False
        self._retry_policy = retry_policy if retry_policy is not None else NETWORK_RETRY

    def close(self) -> None:
        """Close the embedding service and release resources."""
        if not self._closed and self._service != ffi.NULL:
            _close_dependents(self)
            lib.gv_embedding_service_destroy(self._service)
            self._service = ffi.NULL
            self._closed = True
    
    def generate(self, text: str) -> Optional[Sequence[float]]:
        """Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector or None on error
        """
        try:
            return call_with_retry(
                lambda: self._generate_once(text),
                self._retry_policy,
                operation="embedding_generate",
            )
        except RuntimeError:
            return None

    def _generate_once(self, text: str) -> Sequence[float]:
        if self._closed:
            raise ValueError("Embedding service is closed")
        
        embedding_dim_ptr = ffi.new("size_t *")
        embedding_ptr = ffi.new("float **")
        
        result = lib.gv_embedding_generate(
            self._service, text.encode(), embedding_dim_ptr, embedding_ptr
        )
        
        if result != 0:
            raise RuntimeError("gv_embedding_generate failed")
        
        if embedding_ptr[0] == ffi.NULL:
            raise RuntimeError("gv_embedding_generate returned NULL")
        
        embedding = [embedding_ptr[0][i] for i in range(embedding_dim_ptr[0])]
        lib.gv_free(embedding_ptr[0])
        
        return embedding
    
    def generate_batch(self, texts: Sequence[str]) -> list[Optional[Sequence[float]]]:
        """Generate embeddings for multiple texts (batch operation).
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors (None for failed embeddings)
        """
        if self._closed:
            raise ValueError("Embedding service is closed")
        
        if not texts:
            return []
        
        text_ptrs = [ffi.new("char[]", text.encode()) for text in texts]
        text_array = ffi.new("char *[]", text_ptrs)
        
        embedding_dims_ptr = ffi.new("size_t **")
        embeddings_ptr = ffi.new("float ***")
        
        result = lib.gv_embedding_generate_batch(
            self._service, text_array, len(texts), embedding_dims_ptr, embeddings_ptr
        )
        
        if result < 0:
            return [None] * len(texts)

        if embeddings_ptr[0] == ffi.NULL:
            return [None] * len(texts)

        embeddings: list[Optional[Sequence[float]]] = []
        for i in range(len(texts)):
            if embeddings_ptr[0][i] != ffi.NULL and embedding_dims_ptr[0][i] > 0:
                emb: list[float] = [embeddings_ptr[0][i][j] for j in range(embedding_dims_ptr[0][i])]
                lib.gv_free(embeddings_ptr[0][i])
                embeddings.append(emb)
            else:
                embeddings.append(None)
        lib.gv_free(embeddings_ptr[0])
        lib.gv_free(embedding_dims_ptr[0])

        return embeddings


class EmbeddingCache(_Closeable):
    """Embedding cache for storing and retrieving embeddings."""

    _cache: CData
    _closed: bool

    def __init__(self, max_size: int = 1000) -> None:
        self._cache = lib.gv_embedding_cache_create(max_size)
        if self._cache == ffi.NULL:
            raise RuntimeError("Failed to create embedding cache")
        self._closed = False

    def close(self) -> None:
        """Close the cache and release resources."""
        if not self._closed and self._cache != ffi.NULL:
            lib.gv_embedding_cache_destroy(self._cache)
            self._cache = ffi.NULL
            self._closed = True
    
    def get(self, text: str) -> Optional[Sequence[float]]:
        """Get embedding from cache.
        
        Args:
            text: Text key
            
        Returns:
            Embedding vector if found, None otherwise
        """
        if self._closed:
            raise ValueError("Cache is closed")
        
        embedding_dim_ptr = ffi.new("size_t *")
        embedding_ptr = ffi.new("float **")
        result = lib.gv_embedding_cache_get_copy(
            self._cache, text.encode(), embedding_dim_ptr, embedding_ptr
        )
        if result != 1 or embedding_ptr[0] == ffi.NULL:
            return None
        try:
            return list(ffi.unpack(embedding_ptr[0], embedding_dim_ptr[0]))
        finally:
            lib.gv_free(embedding_ptr[0])
    
    def put(self, text: str, embedding: Sequence[float]) -> bool:
        """Store embedding in cache.
        
        Args:
            text: Text key
            embedding: Embedding vector
            
        Returns:
            True on success, False on error
        """
        if self._closed:
            raise ValueError("Cache is closed")
        
        c_embedding = ffi.new("float[]", embedding)
        result = lib.gv_embedding_cache_put(
            self._cache, text.encode(), len(embedding), c_embedding
        )
        
        return result == 0
    
    def clear(self) -> None:
        """Clear all entries from cache."""
        if self._closed:
            raise ValueError("Cache is closed")
        lib.gv_embedding_cache_clear(self._cache)
    
    def stats(self) -> dict:
        """Get cache statistics.
        
        Returns:
            Dictionary with 'size', 'hits', 'misses'
        """
        if self._closed:
            raise ValueError("Cache is closed")
        
        size_ptr = ffi.new("size_t *")
        hits_ptr = ffi.new("uint64_t *")
        misses_ptr = ffi.new("uint64_t *")
        
        lib.gv_embedding_cache_stats(self._cache, size_ptr, hits_ptr, misses_ptr)
        
        return {
            'size': size_ptr[0],
            'hits': hits_ptr[0],
            'misses': misses_ptr[0]
        }


class MemoryType(IntEnum):
    FACT = 0
    PREFERENCE = 1
    RELATIONSHIP = 2
    EVENT = 3


class ConsolidationStrategy(IntEnum):
    MERGE = 0
    UPDATE = 1
    LINK = 2
    ARCHIVE = 3


class MemoryLinkType(IntEnum):
    SIMILAR = 0
    SUPPORTS = 1
    CONTRADICTS = 2
    EXTENDS = 3
    CAUSAL = 4
    EXAMPLE = 5
    PREREQUISITE = 6
    TEMPORAL = 7


@dataclass(frozen=True)
class MemoryLink:
    target_memory_id: str
    link_type: MemoryLinkType
    strength: float
    created_at: int
    reason: Optional[str] = None


@dataclass(frozen=True)
class MemoryMetadata:
    memory_id: Optional[str] = None
    memory_type: MemoryType = MemoryType.FACT
    source: Optional[str] = None
    timestamp: Optional[int] = None
    importance_score: float = 0.5
    extraction_metadata: Optional[str] = None
    related_memory_ids: Sequence[str] = ()
    consolidated: bool = False
    valid_from: Optional[int] = None
    valid_to: Optional[int] = None
    access_count: int = 0
    last_accessed: Optional[int] = None


@dataclass(frozen=True)
class MemoryResult:
    memory_id: str
    content: str
    relevance_score: float
    distance: float
    metadata: Optional[MemoryMetadata] = None
    related: Sequence[MemoryResult] = ()


@dataclass
class MemoryLayerConfig:
    extraction_threshold: float = 0.5
    consolidation_threshold: float = 0.85
    default_strategy: ConsolidationStrategy = ConsolidationStrategy.MERGE
    enable_temporal_weighting: bool = True
    enable_relationship_retrieval: bool = True
    max_related_memories: int = 5
    llm_config: Optional[LLMConfig] = None
    use_llm_extraction: bool = True
    use_llm_consolidation: bool = False
    enable_context_graph: bool = False
    context_graph_config: Optional["ContextGraphConfig"] = None
    embedding_callback: Optional[Callable[[str], Sequence[float]]] = None
    embedding_dimension: int = 0
    retry: Optional[RetryPolicy] = None


def _create_c_metadata(meta: Optional[MemoryMetadata], keep: list) -> CData:
    """Convert Python MemoryMetadata to C structure.

    Args:
        meta: Python memory metadata object, or None.
        keep: Receives the buffers the structure points into.

    Returns:
        CFFI pointer to GV_MemoryMetadata, or ffi.NULL if meta is None.
    """
    if meta is None:
        return ffi.NULL

    c_meta = ffi.new("GV_MemoryMetadata *")
    c_meta.memory_id = _cstr(meta.memory_id, keep) if meta.memory_id else ffi.NULL
    c_meta.memory_type = int(meta.memory_type)
    c_meta.source = _cstr(meta.source, keep) if meta.source else ffi.NULL
    c_meta.timestamp = meta.timestamp if meta.timestamp else 0
    c_meta.last_accessed = meta.last_accessed if meta.last_accessed else 0
    c_meta.access_count = meta.access_count
    c_meta.importance_score = meta.importance_score
    c_meta.extraction_metadata = _cstr(meta.extraction_metadata, keep) if meta.extraction_metadata else ffi.NULL
    c_meta.related_count = len(meta.related_memory_ids) if meta.related_memory_ids else 0
    c_meta.links = ffi.NULL
    c_meta.link_count = 0
    c_meta.consolidated = 1 if meta.consolidated else 0
    c_meta.valid_from = meta.valid_from if meta.valid_from else 0
    c_meta.valid_to = meta.valid_to if meta.valid_to else 0

    if meta.related_memory_ids:
        related = ffi.new("char*[]", [_cstr(id, keep) for id in meta.related_memory_ids])
        keep.append(related)
        c_meta.related_memory_ids = related
    else:
        c_meta.related_memory_ids = ffi.NULL

    return c_meta


def _copy_memory_metadata(c_meta_ptr: CData) -> Optional[MemoryMetadata]:
    """Copy C memory metadata structure to Python object.

    Args:
        c_meta_ptr: CFFI pointer to GV_MemoryMetadata structure.

    Returns:
        Python MemoryMetadata object, or None on error.
    """
    if c_meta_ptr == ffi.NULL:
        return None

    try:
        memory_id = _str(c_meta_ptr.memory_id, None)
        source = _str(c_meta_ptr.source, None)
        extraction_metadata = _str(c_meta_ptr.extraction_metadata, None)

        related_ids = []
        if c_meta_ptr.related_memory_ids != ffi.NULL and c_meta_ptr.related_count > 0:
            for i in range(c_meta_ptr.related_count):
                if c_meta_ptr.related_memory_ids[i] != ffi.NULL:
                    related_ids.append(ffi.string(c_meta_ptr.related_memory_ids[i]).decode("utf-8"))

        return MemoryMetadata(
            memory_id=memory_id,
            memory_type=MemoryType(int(c_meta_ptr.memory_type)),
            source=source,
            timestamp=int(c_meta_ptr.timestamp) if c_meta_ptr.timestamp > 0 else None,
            importance_score=float(c_meta_ptr.importance_score),
            extraction_metadata=extraction_metadata,
            related_memory_ids=tuple(related_ids),
            consolidated=bool(c_meta_ptr.consolidated),
            valid_from=int(c_meta_ptr.valid_from) if c_meta_ptr.valid_from > 0 else None,
            valid_to=int(c_meta_ptr.valid_to) if c_meta_ptr.valid_to > 0 else None,
            access_count=int(c_meta_ptr.access_count),
            last_accessed=int(c_meta_ptr.last_accessed) if c_meta_ptr.last_accessed > 0 else None,
        )
    except (AttributeError, TypeError, ValueError, UnicodeDecodeError):
        return None


def _copy_memory_result(c_result_ptr: CData) -> Optional[MemoryResult]:
    """Copy C memory result structure to Python object.

    Args:
        c_result_ptr: CFFI pointer to GV_MemoryResult structure.

    Returns:
        Python MemoryResult object, or None on error.
    """
    if c_result_ptr == ffi.NULL:
        return None

    try:
        memory_id = _str(c_result_ptr.memory_id)
        content = _str(c_result_ptr.content)
        
        metadata = _copy_memory_metadata(c_result_ptr.metadata) if c_result_ptr.metadata != ffi.NULL else None
        
        related = []
        if c_result_ptr.related != ffi.NULL and c_result_ptr.related_count > 0:
            for i in range(c_result_ptr.related_count):
                if c_result_ptr.related[i] != ffi.NULL:
                    rel = _copy_memory_result(c_result_ptr.related[i])
                    if rel:
                        related.append(rel)
        
        return MemoryResult(
            memory_id=memory_id,
            content=content,
            relevance_score=float(c_result_ptr.relevance_score),
            distance=float(c_result_ptr.distance),
            metadata=metadata,
            related=tuple(related)
        )
    except (AttributeError, TypeError, ValueError, UnicodeDecodeError):
        return None


class MemoryLayer(_Closeable):
    """Memory layer for semantic memory storage and retrieval."""

    _layer: CData
    _db: Database
    _closed: bool
    _owned: bool
    _retry_policy: RetryPolicy
    _c_refs: list

    def __init__(self, db: Database, config: Optional[MemoryLayerConfig] = None) -> None:
        if db._closed:
            raise ValueError("Database is closed")

        if config is None:
            config = MemoryLayerConfig()
        self._retry_policy = config.retry if config.retry is not None else db._retry_policy
        self._c_refs = []

        c_config = ffi.new("GV_MemoryLayerConfig *")
        c_config.extraction_threshold = config.extraction_threshold
        c_config.consolidation_threshold = config.consolidation_threshold
        c_config.default_strategy = int(config.default_strategy)
        c_config.enable_temporal_weighting = 1 if config.enable_temporal_weighting else 0
        c_config.enable_relationship_retrieval = 1 if config.enable_relationship_retrieval else 0
        c_config.max_related_memories = config.max_related_memories
        c_config.use_llm_extraction = 1 if config.use_llm_extraction else 0
        c_config.use_llm_consolidation = 1 if config.use_llm_consolidation else 0
        c_config.context_graph_config = ffi.NULL
        c_config.enable_context_graph = 0

        if config.enable_context_graph:
            cg_cfg = config.context_graph_config or ContextGraphConfig()
            if config.embedding_callback is not None and cg_cfg.embedding_callback is None:
                cg_cfg.embedding_callback = config.embedding_callback
            if config.embedding_dimension > 0 and cg_cfg.embedding_dimension <= 0:
                cg_cfg.embedding_dimension = config.embedding_dimension
            c_cg = cg_cfg._to_c_config()
            self._c_refs.append(c_cg)
            c_config.context_graph_config = c_cg
            c_config.enable_context_graph = 1

        if config.llm_config:
            c_llm_config, _llm_refs = config.llm_config._to_c_config()
            self._c_refs.extend(_llm_refs)
            c_config.llm_config = c_llm_config
        else:
            c_config.llm_config = ffi.NULL
        
        self._layer = lib.gv_memory_layer_create(db._db, c_config)
        if self._layer == ffi.NULL:
            raise RuntimeError("Failed to create memory layer")
        
        self._db = db
        _depend(self, "db", db)
        if config.enable_context_graph:
            _depend(self, "embedding_service", cg_cfg.embedding_service)
        self._closed = False
        self._owned = True

    @classmethod
    def borrow(cls, handle: CData, db: Database) -> "MemoryLayer":
        """Wrap a non-owning memory layer handle (e.g. from replication routing)."""
        obj = cls.__new__(cls)
        obj._layer = handle
        obj._db = db
        _depend(obj, "db", db)
        obj._closed = False
        obj._owned = False
        obj._retry_policy = db._retry_policy
        return obj

    def close(self) -> None:
        """Close the memory layer and release resources."""
        if not self._closed and self._layer != ffi.NULL:
            _close_dependents(self)
            if self._owned:
                lib.gv_memory_layer_destroy(self._layer)
            self._layer = ffi.NULL
            self._closed = True
    
    def add(
        self,
        content: str,
        embedding: Sequence[float],
        metadata: Optional[MemoryMetadata] = None,
        *,
        ingest_context: bool = True,
    ) -> str:
        return call_with_retry(
            lambda: self._add_once(content, embedding, metadata, ingest_context=ingest_context),
            self._retry_policy,
            operation="memory_add",
        )

    def _add_once(
        self,
        content: str,
        embedding: Sequence[float],
        metadata: Optional[MemoryMetadata],
        *,
        ingest_context: bool = True,
    ) -> str:
        if self._closed:
            raise ValueError("Memory layer is closed")
        
        if len(embedding) != self._db.dimension:
            raise ValueError(f"Embedding dimension {len(embedding)} does not match database dimension {self._db.dimension}")
        
        c_embedding = ffi.new("float[]", embedding)
        keep: list = []
        c_meta = _create_c_metadata(metadata, keep) if metadata else ffi.NULL
        
        memory_id_ptr = lib.gv_memory_add_opts(
            self._layer,
            content.encode(),
            c_embedding,
            c_meta,
            1 if ingest_context else 0,
        )
        if memory_id_ptr == ffi.NULL:
            raise RuntimeError("Failed to add memory")
        
        memory_id = ffi.string(memory_id_ptr).decode("utf-8")
        lib.gv_free(memory_id_ptr)
        
        return memory_id
    
    def extract_from_conversation(self, conversation: str, conversation_id: Optional[str] = None) -> list[str]:
        if self._closed:
            raise ValueError("Memory layer is closed")
        
        conv_id_bytes = conversation_id.encode() if conversation_id else ffi.NULL
        embeddings_ptr = ffi.new("float**")
        count_ptr = ffi.new("size_t *")
        
        memory_ids_ptr = lib.gv_memory_extract_from_conversation(
            self._layer, conversation.encode(), conv_id_bytes, embeddings_ptr, count_ptr
        )
        
        if memory_ids_ptr == ffi.NULL:
            return []
        
        count = int(count_ptr[0])
        memory_ids = []
        for i in range(count):
            if memory_ids_ptr[i] != ffi.NULL:
                memory_ids.append(ffi.string(memory_ids_ptr[i]).decode("utf-8"))
                lib.gv_free(memory_ids_ptr[i])
        
        lib.gv_free(memory_ids_ptr)
        if embeddings_ptr[0] != ffi.NULL:
            lib.gv_free(embeddings_ptr[0])
        
        return memory_ids
    
    def extract_from_text(self, text: str, source: Optional[str] = None) -> list[str]:
        if self._closed:
            raise ValueError("Memory layer is closed")
        
        source_bytes = source.encode() if source else ffi.NULL
        embeddings_ptr = ffi.new("float**")
        count_ptr = ffi.new("size_t *")
        
        memory_ids_ptr = lib.gv_memory_extract_from_text(
            self._layer, text.encode(), source_bytes, embeddings_ptr, count_ptr
        )
        
        if memory_ids_ptr == ffi.NULL:
            return []
        
        count = int(count_ptr[0])
        memory_ids = []
        for i in range(count):
            if memory_ids_ptr[i] != ffi.NULL:
                memory_ids.append(ffi.string(memory_ids_ptr[i]).decode("utf-8"))
                lib.gv_free(memory_ids_ptr[i])
        
        lib.gv_free(memory_ids_ptr)
        if embeddings_ptr[0] != ffi.NULL:
            lib.gv_free(embeddings_ptr[0])
        
        return memory_ids
    
    def consolidate(self, threshold: Optional[float] = None, strategy: Optional[ConsolidationStrategy] = None) -> int:
        if self._closed:
            raise ValueError("Memory layer is closed")
        
        actual_threshold = threshold if threshold is not None else -1.0
        actual_strategy = int(strategy) if strategy is not None else -1
        
        result = lib.gv_memory_consolidate(self._layer, actual_threshold, actual_strategy)
        if result < 0:
            raise RuntimeError("Failed to consolidate memories")
        
        return result
    
    def search(self, query_embedding: Sequence[float], k: int = 10, distance: DistanceType = DistanceType.COSINE) -> list[MemoryResult]:
        if self._closed:
            raise ValueError("Memory layer is closed")
        
        if len(query_embedding) != self._db.dimension:
            raise ValueError(f"Query embedding dimension {len(query_embedding)} does not match database dimension {self._db.dimension}")
        
        c_embedding = ffi.new("float[]", query_embedding)
        c_results = ffi.new("GV_MemoryResult[]", k)
        
        count = lib.gv_memory_search(self._layer, c_embedding, k, c_results, int(distance))
        if count < 0:
            raise RuntimeError("Failed to search memories")
        
        results = []
        for i in range(count):
            result = _copy_memory_result(c_results + i)
            if result:
                results.append(result)
            lib.gv_memory_result_free(c_results + i)
        
        return results

    def search_advanced(
        self,
        query_embedding: Sequence[float],
        k: int = 10,
        distance: DistanceType = DistanceType.COSINE,
        *,
        temporal_weight: float = 0.0,
        importance_weight: float = 0.4,
        include_linked: bool = True,
        link_boost: float = 0.1,
        min_timestamp: int = 0,
        max_timestamp: int = 0,
        memory_type: int = -1,
        source: Optional[str] = None,
        candidate_vector_indices: Optional[Sequence[int]] = None,
    ) -> list[MemoryResult]:
        if self._closed:
            raise ValueError("Memory layer is closed")
        if len(query_embedding) != self._db.dimension:
            raise ValueError(
                f"Query embedding dimension {len(query_embedding)} does not match "
                f"database dimension {self._db.dimension}"
            )
        opts = ffi.new("GV_MemorySearchOptions *")
        opts[0] = lib.gv_memory_search_options_default()
        opts[0].temporal_weight = temporal_weight
        opts[0].importance_weight = importance_weight
        opts[0].include_linked = 1 if include_linked else 0
        opts[0].link_boost = link_boost
        opts[0].min_timestamp = min_timestamp
        opts[0].max_timestamp = max_timestamp
        opts[0].memory_type = memory_type
        c_source = ffi.new("char[]", source.encode()) if source else ffi.NULL
        opts[0].source = c_source
        c_idx = None
        if candidate_vector_indices:
            c_idx = ffi.new("size_t[]", list(candidate_vector_indices))
            opts[0].candidate_vector_indices = c_idx
            opts[0].candidate_count = len(candidate_vector_indices)
        c_embedding = ffi.new("float[]", query_embedding)
        c_results = ffi.new("GV_MemoryResult[]", k)
        count = lib.gv_memory_search_advanced(
            self._layer, c_embedding, k, c_results, int(distance), opts,
        )
        if count < 0:
            raise RuntimeError("Failed to search memories (advanced)")
        results: list[MemoryResult] = []
        for i in range(count):
            result = _copy_memory_result(c_results + i)
            if result:
                results.append(result)
            lib.gv_memory_result_free(c_results + i)
        return results
    
    def get(self, memory_id: str) -> Optional[MemoryResult]:
        if self._closed:
            raise ValueError("Memory layer is closed")
        
        c_result = ffi.new("GV_MemoryResult *")
        ret = lib.gv_memory_get(self._layer, memory_id.encode(), c_result)
        
        if ret != 0:
            return None
        
        result = _copy_memory_result(c_result)
        lib.gv_memory_result_free(c_result)
        return result
    
    def delete(self, memory_id: str) -> bool:
        if self._closed:
            raise ValueError("Memory layer is closed")
        
        result = lib.gv_memory_delete(self._layer, memory_id.encode())
        return result == 0

    def update(
        self,
        memory_id: str,
        *,
        embedding: Optional[Sequence[float]] = None,
        metadata: Optional[MemoryMetadata] = None,
    ) -> bool:
        if self._closed:
            raise ValueError("Memory layer is closed")
        c_embedding = ffi.NULL
        if embedding is not None:
            if len(embedding) != self._db.dimension:
                raise ValueError(
                    f"Embedding dimension {len(embedding)} does not match "
                    f"database dimension {self._db.dimension}"
                )
            c_embedding = ffi.new("float[]", list(embedding))
        keep: list = []
        c_meta = _create_c_metadata(metadata, keep) if metadata else ffi.NULL
        result = lib.gv_memory_update(
            self._layer, memory_id.encode(), c_embedding, c_meta,
        )
        return result == 0

    def link_create(
        self,
        source_id: str,
        target_id: str,
        link_type: MemoryLinkType,
        *,
        strength: float = 1.0,
        reason: Optional[str] = None,
    ) -> None:
        if self._closed:
            raise ValueError("Memory layer is closed")
        reason_bytes = reason.encode() if reason else ffi.NULL
        rc = lib.gv_memory_link_create(
            self._layer,
            source_id.encode(),
            target_id.encode(),
            int(link_type),
            strength,
            reason_bytes,
        )
        if rc != 0:
            raise RuntimeError("Failed to create memory link")

    def link_remove(self, source_id: str, target_id: str) -> None:
        if self._closed:
            raise ValueError("Memory layer is closed")
        rc = lib.gv_memory_link_remove(
            self._layer, source_id.encode(), target_id.encode(),
        )
        if rc != 0:
            raise RuntimeError("Failed to remove memory link")

    def links(self, memory_id: str, *, max_links: int = 64) -> list[MemoryLink]:
        if self._closed:
            raise ValueError("Memory layer is closed")
        c_links = ffi.new("GV_MemoryLink[]", max_links)
        n = lib.gv_memory_link_get(self._layer, memory_id.encode(), c_links, max_links)
        if n < 0:
            raise RuntimeError("Failed to get memory links")
        out: list[MemoryLink] = []
        for i in range(n):
            link = c_links[i]
            target = (
                ffi.string(link.target_memory_id).decode()
                if link.target_memory_id != ffi.NULL
                else ""
            )
            reason = (
                ffi.string(link.reason).decode()
                if link.reason != ffi.NULL
                else None
            )
            out.append(
                MemoryLink(
                    target_memory_id=target,
                    link_type=MemoryLinkType(int(link.link_type)),
                    strength=float(link.strength),
                    created_at=int(link.created_at),
                    reason=reason,
                )
            )
            lib.gv_memory_link_free(c_links + i)
        return out

    def record_access(self, memory_id: str, relevance: float = 1.0) -> None:
        if self._closed:
            raise ValueError("Memory layer is closed")
        rc = lib.gv_memory_record_access(
            self._layer, memory_id.encode(), relevance,
        )
        if rc != 0:
            raise RuntimeError("Failed to record memory access")

    def extract_context_entities(self, text: str) -> list[str]:
        """Extract entity names from text into the layer context graph."""
        if self._closed:
            raise ValueError("Memory layer is closed")
        names_ptr = ffi.new("char ***")
        count_ptr = ffi.new("size_t *")
        rc = lib.gv_memory_layer_extract_context_entities(
            self._layer, text.encode(), names_ptr, count_ptr,
        )
        if rc != 0:
            raise RuntimeError("Failed to extract context entities")
        count = int(count_ptr[0])
        if count == 0 or names_ptr[0] == ffi.NULL:
            return []
        out: list[str] = []
        try:
            for i in range(count):
                name_ptr = names_ptr[0][i]
                if name_ptr != ffi.NULL:
                    out.append(ffi.string(name_ptr).decode("utf-8"))
        finally:
            lib.gv_memory_layer_free_context_entity_names(names_ptr[0], count)
        return out


class EntityType(IntEnum):
    PERSON = 0
    ORGANIZATION = 1
    LOCATION = 2
    EVENT = 3
    OBJECT = 4
    CONCEPT = 5
    USER = 6


@dataclass
class GraphEntity:
    entity_id: Optional[str] = None
    name: str = ""
    entity_type: EntityType = EntityType.PERSON
    embedding: Optional[Sequence[float]] = None
    embedding_dim: int = 0
    created: int = 0
    updated: int = 0
    mentions: int = 0
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    run_id: Optional[str] = None

    def _to_c_entity(self, keep: list) -> CData:
        """Convert to C entity structure.

        Args:
            keep: Receives the buffers the structure points into.

        Returns:
            CFFI pointer to GV_GraphEntity structure.
        """
        c_entity = ffi.new("GV_GraphEntity *")
        if self.entity_id:
            c_entity.entity_id = _cstr(self.entity_id, keep)
        if self.name:
            c_entity.name = _cstr(self.name, keep)
        c_entity.entity_type = int(self.entity_type)
        if self.embedding:
            embedding = ffi.new("float[]", self.embedding)
            keep.append(embedding)
            c_entity.embedding = embedding
            c_entity.embedding_dim = len(self.embedding)
        c_entity.created = self.created
        c_entity.updated = self.updated
        c_entity.mentions = self.mentions
        if self.user_id:
            c_entity.user_id = _cstr(self.user_id, keep)
        if self.agent_id:
            c_entity.agent_id = _cstr(self.agent_id, keep)
        if self.run_id:
            c_entity.run_id = _cstr(self.run_id, keep)
        return c_entity


@dataclass
class GraphRelationship:
    relationship_id: Optional[str] = None
    source_entity_id: str = ""
    destination_entity_id: str = ""
    relationship_type: str = ""
    created: int = 0
    updated: int = 0
    mentions: int = 0

    def _to_c_relationship(self, keep: list) -> CData:
        """Convert to C relationship structure.

        Args:
            keep: Receives the buffers the structure points into.

        Returns:
            CFFI pointer to GV_GraphRelationship structure.
        """
        c_rel = ffi.new("GV_GraphRelationship *")
        if self.relationship_id:
            c_rel.relationship_id = _cstr(self.relationship_id, keep)
        else:
            c_rel.relationship_id = ffi.NULL
        if self.source_entity_id:
            c_rel.source_entity_id = _cstr(self.source_entity_id, keep)
        else:
            c_rel.source_entity_id = ffi.NULL
        if self.destination_entity_id:
            c_rel.destination_entity_id = _cstr(self.destination_entity_id, keep)
        else:
            c_rel.destination_entity_id = ffi.NULL
        if self.relationship_type:
            c_rel.relationship_type = _cstr(self.relationship_type, keep)
        else:
            c_rel.relationship_type = ffi.NULL
        c_rel.created = self.created
        c_rel.updated = self.updated
        c_rel.mentions = self.mentions
        return c_rel


@dataclass
class GraphQueryResult:
    source_name: str = ""
    relationship_type: str = ""
    destination_name: str = ""
    similarity: float = 0.0


@dataclass
class ContextGraphConfig:
    llm: Optional[LLM] = None
    similarity_threshold: float = 0.7
    enable_entity_extraction: bool = True
    enable_relationship_extraction: bool = True
    max_traversal_depth: int = 3
    max_results: int = 100
    embedding_callback: Optional[Callable[[str], Sequence[float]]] = None
    embedding_dimension: int = 0
    embedding_service: Optional[EmbeddingService] = None

    def _to_c_config(self) -> CData:
        """Convert to C configuration structure.

        Returns:
            CFFI pointer to GV_ContextGraphConfig structure.
        """
        c_config = ffi.new("GV_ContextGraphConfig *")
        if self.llm is not None:
            if hasattr(self.llm, '_llm'):
                c_config.llm = self.llm._llm
            else:
                c_config.llm = ffi.NULL
        else:
            c_config.llm = ffi.NULL

        if self.embedding_service is not None:
            if hasattr(self.embedding_service, '_service'):
                c_config.embedding_service = self.embedding_service._service
            else:
                c_config.embedding_service = ffi.NULL
        else:
            c_config.embedding_service = ffi.NULL

        c_config.similarity_threshold = self.similarity_threshold
        c_config.enable_entity_extraction = 1 if self.enable_entity_extraction else 0
        c_config.enable_relationship_extraction = 1 if self.enable_relationship_extraction else 0
        c_config.max_traversal_depth = self.max_traversal_depth
        c_config.max_results = self.max_results

        c_config.embedding_callback = ffi.NULL
        c_config.embedding_user_data = ffi.NULL
        c_config.embedding_dimension = self.embedding_dimension

        return c_config


class ContextGraph(_Closeable):
    """Context graph for entity and relationship extraction and querying."""

    _graph: CData
    _config: ContextGraphConfig
    _closed: bool

    def __init__(self, config: Optional[ContextGraphConfig] = None) -> None:
        if config is None:
            config = ContextGraphConfig()

        c_config = config._to_c_config()
        self._graph = lib.gv_context_graph_create(c_config)
        if self._graph == ffi.NULL:
            raise RuntimeError("Failed to create context graph")
        _depend(self, "llm", config.llm)
        _depend(self, "embedding_service", config.embedding_service)
        self._config = config
        self._closed = False

    def close(self) -> None:
        """Close the context graph and release resources."""
        if not self._closed and self._graph != ffi.NULL:
            lib.gv_context_graph_destroy(self._graph)
            self._graph = ffi.NULL
            self._closed = True
    
    def extract(
        self,
        text: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        generate_embeddings: Optional[Callable[[str], Sequence[float]]] = None,
        use_batch_embeddings: bool = True,
    ) -> tuple[list[GraphEntity], list[GraphRelationship]]:
        """Extract entities and relationships from text.

        Args:
            text: Text to extract from.
            user_id: Optional user ID filter.
            agent_id: Optional agent ID filter.
            run_id: Optional run ID filter.
            generate_embeddings: Optional callback to generate embeddings for extracted entities.
            use_batch_embeddings: If True and embedding_service is set, use batch generation.

        Returns:
            Tuple of (entities, relationships) extracted from the text.
        """
        entities_ptr = ffi.new("GV_GraphEntity **")
        entity_count_ptr = ffi.new("size_t *")
        relationships_ptr = ffi.new("GV_GraphRelationship **")
        relationship_count_ptr = ffi.new("size_t *")
        
        user_id_bytes = user_id.encode() if user_id else ffi.NULL
        agent_id_bytes = agent_id.encode() if agent_id else ffi.NULL
        run_id_bytes = run_id.encode() if run_id else ffi.NULL
        
        result = lib.gv_context_graph_extract(
            self._graph, text.encode(), 
            user_id_bytes, agent_id_bytes, run_id_bytes,
            entities_ptr, entity_count_ptr,
            relationships_ptr, relationship_count_ptr
        )
        
        if result != 0:
            raise RuntimeError("Failed to extract entities and relationships")
        
        entities = []
        if entities_ptr[0] != ffi.NULL:
            entity_names = []
            entity_indices = []
            for i in range(entity_count_ptr[0]):
                c_entity = entities_ptr[0] + i
                name = _str(c_entity.name)
                if name:
                    entity_names.append(name)
                    entity_indices.append(i)
            
            embeddings_map: dict[str, Sequence[float]] = {}
            if use_batch_embeddings and self._config.embedding_service and entity_names:
                try:
                    batch_embeddings = self._config.embedding_service.generate_batch(entity_names)
                    embeddings_map = {name: emb for name, emb in zip(entity_names, batch_embeddings) if emb is not None}
                except Exception:
                    pass

            for i in range(entity_count_ptr[0]):
                c_entity = entities_ptr[0] + i
                name = _str(c_entity.name)

                embedding: Optional[Sequence[float]] = None
                embedding_dim = 0
                if c_entity.embedding != ffi.NULL and c_entity.embedding_dim > 0:
                    embedding = [c_entity.embedding[j] for j in range(c_entity.embedding_dim)]
                    embedding_dim = c_entity.embedding_dim
                elif name in embeddings_map:
                    embedding = embeddings_map[name]
                    embedding_dim = len(embedding)
                elif generate_embeddings and name:
                    try:
                        emb_result = generate_embeddings(name)
                        if emb_result:
                            embedding = emb_result
                            embedding_dim = len(embedding)
                    except Exception:
                        pass
                elif self._config.embedding_service and name:
                    try:
                        service_emb = self._config.embedding_service.generate(name)
                        if service_emb:
                            embedding = service_emb
                            embedding_dim = len(embedding)
                    except Exception:
                        pass
                
                entity = GraphEntity(
                    entity_id=_str(c_entity.entity_id, None),
                    name=name,
                    entity_type=EntityType(c_entity.entity_type),
                    embedding=embedding,
                    embedding_dim=embedding_dim,
                    created=c_entity.created,
                    updated=c_entity.updated,
                    mentions=c_entity.mentions,
                    user_id=_str(c_entity.user_id, None),
                    agent_id=_str(c_entity.agent_id, None),
                    run_id=_str(c_entity.run_id, None),
                )
                entities.append(entity)
                lib.gv_graph_entity_free(c_entity)
            lib.gv_free(entities_ptr[0])
        
        relationships = []
        if relationships_ptr[0] != ffi.NULL:
            for i in range(relationship_count_ptr[0]):
                c_rel = relationships_ptr[0] + i
                rel = GraphRelationship(
                    relationship_id=_str(c_rel.relationship_id, None),
                    source_entity_id=_str(c_rel.source_entity_id),
                    destination_entity_id=_str(c_rel.destination_entity_id),
                    relationship_type=_str(c_rel.relationship_type),
                    created=c_rel.created,
                    updated=c_rel.updated,
                    mentions=c_rel.mentions,
                )
                relationships.append(rel)
                lib.gv_graph_relationship_free(c_rel)
            lib.gv_free(relationships_ptr[0])
        
        return entities, relationships
    
    def add_entities(
        self,
        entities: Sequence[GraphEntity],
        generate_embeddings: Optional[Callable[[str], Sequence[float]]] = None,
        use_batch_embeddings: bool = True,
    ) -> None:
        """Add entities to the graph.

        Args:
            entities: List of entities to add.
            generate_embeddings: Optional callback to generate embeddings for entities without them.
            use_batch_embeddings: If True and embedding_service is set, use batch generation.
        """
        if not entities:
            return
        
        entities_needing_embeddings = [
            (i, entity) for i, entity in enumerate(entities)
            if entity.embedding is None and entity.name
        ]
        
        if use_batch_embeddings and self._config.embedding_service and entities_needing_embeddings:
            try:
                entity_names = [entity.name for _, entity in entities_needing_embeddings]
                batch_embeddings = self._config.embedding_service.generate_batch(entity_names)
                for (i, entity), embedding in zip(entities_needing_embeddings, batch_embeddings):
                    if embedding is not None:
                        entity.embedding = embedding
                        entity.embedding_dim = len(embedding)
            except Exception:
                pass
        
        if generate_embeddings or (self._config.embedding_service and not use_batch_embeddings):
            for i, entity in entities_needing_embeddings:
                if entity.embedding is None and entity.name:
                    try:
                        if generate_embeddings:
                            entity.embedding = generate_embeddings(entity.name)
                        elif self._config.embedding_service:
                            entity.embedding = self._config.embedding_service.generate(entity.name)
                        if entity.embedding:
                            entity.embedding_dim = len(entity.embedding)
                    except Exception:
                        pass
        
        keep: list = []
        c_entities = ffi.new("GV_GraphEntity[]", len(entities))
        for i, entity in enumerate(entities):
            c_entity = entity._to_c_entity(keep)
            c_entities[i] = c_entity[0]
        
        result = lib.gv_context_graph_add_entities(self._graph, c_entities, len(entities))
        if result != 0:
            raise RuntimeError("Failed to add entities")
    
    def add_relationships(self, relationships: Sequence[GraphRelationship]) -> None:
        """Add relationships to the graph.

        Args:
            relationships: List of relationships to add.
        """
        if not relationships:
            return
        
        keep: list = []
        c_rels = ffi.new("GV_GraphRelationship[]", len(relationships))
        for i, rel in enumerate(relationships):
            c_rel = rel._to_c_relationship(keep)
            c_rels[i] = c_rel[0]
        
        result = lib.gv_context_graph_add_relationships(self._graph, c_rels, len(relationships))
        if result != 0:
            raise RuntimeError("Failed to add relationships")
    
    def search(
        self,
        query_embedding: Sequence[float],
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        max_results: int = 10,
    ) -> list[GraphQueryResult]:
        """Search for related entities in the graph.

        Args:
            query_embedding: Query embedding vector.
            user_id: Optional user ID filter.
            agent_id: Optional agent ID filter.
            run_id: Optional run ID filter.
            max_results: Maximum number of results to return.

        Returns:
            List of graph query results ordered by similarity.
        """
        c_embedding = ffi.new("float[]", query_embedding)
        c_results = ffi.new("GV_GraphQueryResult[]", max_results)
        
        user_id_bytes = user_id.encode() if user_id else ffi.NULL
        agent_id_bytes = agent_id.encode() if agent_id else ffi.NULL
        run_id_bytes = run_id.encode() if run_id else ffi.NULL
        
        count = lib.gv_context_graph_search(
            self._graph, c_embedding, len(query_embedding),
            user_id_bytes, agent_id_bytes, run_id_bytes,
            c_results, max_results
        )
        
        if count < 0:
            raise RuntimeError("Failed to search graph")
        
        results = []
        for i in range(count):
            result = GraphQueryResult(
                source_name=_str(c_results[i].source_name),
                relationship_type=_str(c_results[i].relationship_type),
                destination_name=_str(c_results[i].destination_name),
                similarity=c_results[i].similarity,
            )
            results.append(result)
            lib.gv_graph_query_result_free(c_results + i)
        
        return results

    
    def get_related(self, entity_id: str, max_depth: int = 3, max_results: int = 10) -> list[GraphQueryResult]:
        """Get related entities for a given entity.

        Args:
            entity_id: ID of the entity to find relationships for.
            max_depth: Maximum graph traversal depth.
            max_results: Maximum number of results to return.

        Returns:
            List of graph query results representing related entities.
        """
        c_results = ffi.new("GV_GraphQueryResult[]", max_results)

        count = lib.gv_context_graph_get_related(
            self._graph, entity_id.encode(), max_depth, c_results, max_results
        )

        if count < 0:
            raise RuntimeError("Failed to get related entities")

        results = []
        for i in range(count):
            result = GraphQueryResult(
                source_name=_str(c_results[i].source_name),
                relationship_type=_str(c_results[i].relationship_type),
                destination_name=_str(c_results[i].destination_name),
                similarity=c_results[i].similarity,
            )
            results.append(result)
            lib.gv_graph_query_result_free(c_results + i)

        return results


class GPUDistanceMetric(IntEnum):
    EUCLIDEAN = 0
    COSINE = 1
    DOT_PRODUCT = 2
    MANHATTAN = 3


@dataclass(frozen=True)
class GPUDeviceInfo:
    device_id: int
    name: str
    total_memory: int
    free_memory: int
    compute_capability_major: int
    compute_capability_minor: int
    multiprocessor_count: int
    max_threads_per_block: int
    warp_size: int


@dataclass(frozen=True)
class GPUStats:
    total_searches: int
    total_vectors_processed: int
    total_distance_computations: int
    total_gpu_time_ms: float
    total_transfer_time_ms: float
    avg_search_time_ms: float
    peak_memory_usage: int
    current_memory_usage: int


@dataclass
class GPUConfig:
    device_id: int = -1
    max_vectors_per_batch: int = 65536
    max_query_batch_size: int = 1024
    enable_tensor_cores: bool = True
    enable_async_transfers: bool = True
    stream_count: int = 4
    memory_initial_size: int = 256 * 1024 * 1024
    memory_max_size: int = 2 * 1024 * 1024 * 1024
    memory_allow_growth: bool = True


@dataclass
class GPUSearchParams:
    metric: GPUDistanceMetric = GPUDistanceMetric.EUCLIDEAN
    k: int = 10
    radius: float = 0.0
    use_precomputed_norms: bool = True


def gpu_available() -> bool:
    """Check if CUDA is available."""
    return bool(lib.gv_gpu_available())


def gpu_device_count() -> int:
    """Get the number of CUDA devices."""
    return int(lib.gv_gpu_device_count())


def gpu_get_device_info(device_id: int) -> GPUDeviceInfo | None:
    """Get device information for a CUDA device."""
    info = ffi.new("GV_GPUDeviceInfo *")
    if lib.gv_gpu_get_device_info(device_id, info) != 0:
        return None
    return GPUDeviceInfo(
        device_id=info.device_id,
        name=ffi.string(info.name).decode("utf-8"),
        total_memory=info.total_memory,
        free_memory=info.free_memory,
        compute_capability_major=info.compute_capability_major,
        compute_capability_minor=info.compute_capability_minor,
        multiprocessor_count=info.multiprocessor_count,
        max_threads_per_block=info.max_threads_per_block,
        warp_size=info.warp_size,
    )


class GPUContext(_Closeable):
    """GPU context for CUDA-accelerated operations."""

    _ctx: CData
    _closed: bool

    def __init__(self, config: GPUConfig | None = None) -> None:
        c_config = ffi.new("GV_GPUConfig *")
        lib.gv_gpu_config_init(c_config)
        if config:
            c_config.device_id = config.device_id
            c_config.max_vectors_per_batch = config.max_vectors_per_batch
            c_config.max_query_batch_size = config.max_query_batch_size
            c_config.enable_tensor_cores = 1 if config.enable_tensor_cores else 0
            c_config.enable_async_transfers = 1 if config.enable_async_transfers else 0
            c_config.stream_count = config.stream_count
            c_config.memory.initial_size = config.memory_initial_size
            c_config.memory.max_size = config.memory_max_size
            c_config.memory.allow_growth = 1 if config.memory_allow_growth else 0
        self._ctx = lib.gv_gpu_create(c_config)
        if self._ctx == ffi.NULL:
            raise RuntimeError("Failed to create GPU context")
        self._closed = False

    def close(self) -> None:
        if not self._closed and self._ctx != ffi.NULL:
            _close_dependents(self)
            lib.gv_gpu_destroy(self._ctx)
            self._ctx = ffi.NULL
            self._closed = True

    def synchronize(self) -> None:
        if lib.gv_gpu_synchronize(self._ctx) != 0:
            raise RuntimeError("GPU synchronization failed")

    def get_stats(self) -> GPUStats:
        stats = ffi.new("GV_GPUStats *")
        if lib.gv_gpu_get_stats(self._ctx, stats) != 0:
            raise RuntimeError("Failed to get GPU stats")
        return GPUStats(
            total_searches=stats.total_searches,
            total_vectors_processed=stats.total_vectors_processed,
            total_distance_computations=stats.total_distance_computations,
            total_gpu_time_ms=stats.total_gpu_time_ms,
            total_transfer_time_ms=stats.total_transfer_time_ms,
            avg_search_time_ms=stats.avg_search_time_ms,
            peak_memory_usage=stats.peak_memory_usage,
            current_memory_usage=stats.current_memory_usage,
        )

    def reset_stats(self) -> None:
        if lib.gv_gpu_reset_stats(self._ctx) != 0:
            raise RuntimeError("Failed to reset GPU stats")

    def get_error(self) -> str | None:
        err = lib.gv_gpu_get_error(self._ctx)
        if err == ffi.NULL:
            return None
        return ffi.string(err).decode("utf-8")


class GPUIndex(_Closeable):
    """GPU index for accelerated k-NN search."""

    _index: CData
    _dimension: int
    _closed: bool

    def __init__(self, ctx: GPUContext, vectors: Sequence[Sequence[float]] | None = None,
                 db: Database | None = None) -> None:
        if vectors is not None:
            count = len(vectors)
            if count == 0:
                raise ValueError("vectors cannot be empty")
            self._dimension = len(vectors[0])
            vec_buf = _float_rows(vectors, self._dimension)
            self._index = lib.gv_gpu_index_create(ctx._ctx, vec_buf, count, self._dimension)
        elif db is not None:
            self._dimension = db.dimension
            self._index = lib.gv_gpu_index_from_db(ctx._ctx, db._db)
        else:
            raise ValueError("Either vectors or db must be provided")
        if self._index == ffi.NULL:
            raise RuntimeError("Failed to create GPU index")
        _depend(self, "ctx", ctx)
        self._closed = False

    def close(self) -> None:
        if not self._closed and self._index != ffi.NULL:
            lib.gv_gpu_index_destroy(self._index)
            self._index = ffi.NULL
            self._closed = True

    def add(self, vectors: Sequence[Sequence[float]]) -> None:
        vec_buf = _float_rows(vectors, self._dimension)
        if lib.gv_gpu_index_add(self._index, vec_buf, len(vectors)) != 0:
            raise RuntimeError("Failed to add vectors to GPU index")

    def search(self, query: Sequence[float], params: GPUSearchParams) -> tuple[list[int], list[float]]:
        _check_dim(query, self._dimension)
        c_params = ffi.new("GV_GPUSearchParams *", {
            "metric": int(params.metric),
            "k": params.k,
            "radius": params.radius,
            "use_precomputed_norms": 1 if params.use_precomputed_norms else 0,
        })
        indices = ffi.new("size_t[]", params.k)
        distances = ffi.new("float[]", params.k)
        query_buf = ffi.new("float[]", list(query))
        n = lib.gv_gpu_index_search(self._index, query_buf, c_params, indices, distances)
        if n < 0:
            raise RuntimeError("GPU index search failed")
        return ([int(indices[i]) for i in range(n)], [float(distances[i]) for i in range(n)])

    def info(self) -> tuple[int, int, int]:
        count = ffi.new("size_t *")
        dimension = ffi.new("size_t *")
        memory = ffi.new("size_t *")
        if lib.gv_gpu_index_info(self._index, count, dimension, memory) != 0:
            raise RuntimeError("Failed to get GPU index info")
        return (int(count[0]), int(dimension[0]), int(memory[0]))


class ServerError(IntEnum):
    OK = 0
    NULL_POINTER = -1
    INVALID_CONFIG = -2
    ALREADY_RUNNING = -3
    NOT_RUNNING = -4
    START_FAILED = -5
    MEMORY = -6
    BIND_FAILED = -7


@dataclass(frozen=True)
class ServerStats:
    total_requests: int
    active_connections: int
    requests_per_second: int
    total_bytes_sent: int
    total_bytes_received: int
    error_count: int


@dataclass
class ServerConfig:
    port: int = 6969
    bind_address: str = "0.0.0.0"
    thread_pool_size: int = 4
    max_connections: int = 100
    request_timeout_ms: int = 30000
    max_request_body_bytes: int = 10 * 1024 * 1024
    enable_cors: bool = False
    cors_origins: str = "*"
    enable_logging: bool = True
    api_key: str | None = None
    allow_unauthenticated: bool = False
    data_dir: str = "./data"
    enable_dashboard: bool = False
    max_requests_per_second: float = 0.0
    rate_limit_burst: int = 10
    auth_manager: "AuthManager | None" = None
    tls_cert_pem: str | None = None
    tls_key_pem: str | None = None
    read_only: bool = False
    rbac: "RBACManager | None" = None
    quota: "QuotaManager | None" = None
    trusted_proxies: str | None = None
    per_ip_connection_limit: int = 32
    rbac_namespace: str | None = None


class Server(_Closeable):
    """HTTP REST API server for GigaVector."""

    _server: CData
    _closed: bool
    _db: Database

    def __init__(self, db: Database, config: ServerConfig | None = None) -> None:
        self._db = db
        _depend(self, "db", db)
        c_config = ffi.new("GV_ServerConfig *")
        lib.gv_server_config_init(c_config)
        self._bind_address = None
        self._cors_origins = None
        self._api_key = None
        if config:
            c_config.port = config.port
            self._bind_address = ffi.new("char[]", config.bind_address.encode())
            c_config.bind_address = self._bind_address
            c_config.thread_pool_size = config.thread_pool_size
            c_config.max_connections = config.max_connections
            c_config.request_timeout_ms = config.request_timeout_ms
            c_config.max_request_body_bytes = config.max_request_body_bytes
            c_config.enable_cors = 1 if config.enable_cors else 0
            self._cors_origins = ffi.new("char[]", config.cors_origins.encode())
            c_config.cors_origins = self._cors_origins
            c_config.enable_logging = 1 if config.enable_logging else 0
            if config.api_key:
                self._api_key = ffi.new("char[]", config.api_key.encode())
                c_config.api_key = self._api_key
            else:
                c_config.api_key = ffi.NULL
            c_config.allow_unauthenticated = 1 if config.allow_unauthenticated else 0
            self._data_dir = ffi.new("char[]", config.data_dir.encode())
            c_config.data_dir = self._data_dir
            c_config.max_requests_per_second = float(config.max_requests_per_second)
            c_config.rate_limit_burst = int(config.rate_limit_burst)
            c_config.read_only = 1 if config.read_only else 0
            c_config.per_ip_connection_limit = int(config.per_ip_connection_limit)
            if (config.tls_cert_pem is None) != (config.tls_key_pem is None):
                raise ValueError("tls_cert_pem and tls_key_pem must be set together")
            self._keepalive: list = []
            c_config.tls_cert_pem = _cstr(config.tls_cert_pem, self._keepalive)
            c_config.tls_key_pem = _cstr(config.tls_key_pem, self._keepalive)
            c_config.trusted_proxies = _cstr(config.trusted_proxies, self._keepalive)
            c_config.rbac_namespace = _cstr(config.rbac_namespace, self._keepalive)
            _depend(self, "auth_manager", config.auth_manager)
            _depend(self, "rbac", config.rbac)
            _depend(self, "quota", config.quota)
            c_config.auth_manager = config.auth_manager._auth if config.auth_manager is not None else ffi.NULL
            c_config.rbac = config.rbac._mgr if config.rbac is not None else ffi.NULL
            c_config.quota = config.quota._mgr if config.quota is not None else ffi.NULL
            if config.enable_dashboard:
                warnings.warn("ServerConfig.enable_dashboard is ignored by the C server; "
                              "run gigavector.dashboard.DashboardServer instead", stacklevel=2)
        self._server = lib.gv_server_create(db._db, c_config)
        if self._server == ffi.NULL:
            raise RuntimeError("Failed to create server")
        self._closed = False

    def close(self) -> None:
        if not self._closed and self._server != ffi.NULL:
            lib.gv_server_destroy(self._server)
            self._server = ffi.NULL
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def set_graphs(self, kg=None, graph=None) -> None:
        """Expose optional KnowledgeGraph / GraphDB under /kg/* and /graph/*."""
        lib.gv_server_set_graphs(
            self._server,
            kg._kg if kg is not None else ffi.NULL,
            graph._g if graph is not None else ffi.NULL,
        )
        _depend(self, "kg", kg)
        _depend(self, "graph", graph)

    def start(self) -> None:
        rc = lib.gv_server_start(self._server)
        if rc != 0:
            raise RuntimeError(f"Failed to start server: {self.error_string(rc)}")

    def stop(self) -> None:
        rc = lib.gv_server_stop(self._server)
        if rc != 0:
            raise RuntimeError(f"Failed to stop server: {self.error_string(rc)}")

    def is_running(self) -> bool:
        return lib.gv_server_is_running(self._server) == 1

    def get_port(self) -> int:
        return int(lib.gv_server_get_port(self._server))

    def get_stats(self) -> ServerStats:
        stats = ffi.new("GV_ServerStats *")
        if lib.gv_server_get_stats(self._server, stats) != 0:
            raise RuntimeError("Failed to get server stats")
        return ServerStats(
            total_requests=stats.total_requests,
            active_connections=stats.active_connections,
            requests_per_second=stats.requests_per_second,
            total_bytes_sent=stats.total_bytes_sent,
            total_bytes_received=stats.total_bytes_received,
            error_count=stats.error_count,
        )

    @staticmethod
    def error_string(error: int) -> str:
        s = lib.gv_server_error_string(error)
        if s == ffi.NULL:
            return "Unknown error"
        return ffi.string(s).decode("utf-8")


def serve_with_dashboard(db: Database, port: int = 6969, **kwargs: Any) -> "DashboardServer":
    """Start a pure-Python dashboard server for the given database.

    Returns a running :class:`~gigavector.dashboard.server.DashboardServer`.
    Call ``server.wait()`` to block the main thread, then ``server.stop()`` when done.

    No C HTTP library (libmicrohttpd) is required.
    """
    from gigavector.dashboard.backend.server import DashboardServer
    server = DashboardServer(db, port=port, **kwargs)
    server.start()
    return server


class BackupCompression(IntEnum):
    NONE = 0
    ZLIB = 1
    LZ4 = 2


@dataclass(frozen=True)
class BackupHeader:
    version: int
    flags: int
    created_at: int
    vector_count: int
    dimension: int
    index_type: int
    original_size: int
    compressed_size: int
    checksum: str


@dataclass(frozen=True)
class BackupResult:
    success: bool
    error_message: str | None
    bytes_processed: int
    vectors_processed: int
    elapsed_seconds: float


@dataclass
class BackupOptions:
    compression: BackupCompression = BackupCompression.NONE
    include_wal: bool = True
    include_metadata: bool = True
    verify_after: bool = True
    encryption_key: str | None = None


@dataclass
class RestoreOptions:
    overwrite: bool = False
    verify_checksum: bool = True
    decryption_key: str | None = None


def _take_backup_result(result: CData, failure: str) -> BackupResult:
    """Copy a C backup result and free it."""
    if result == ffi.NULL:
        raise RuntimeError(failure)
    out = BackupResult(
        success=bool(result.success),
        error_message=_str(result.error_message, None),
        bytes_processed=result.bytes_processed,
        vectors_processed=result.vectors_processed,
        elapsed_seconds=result.elapsed_seconds,
    )
    lib.gv_backup_result_free(result)
    return out


def _restore_options(options: RestoreOptions | None, keep: list) -> CData:
    c_options = ffi.new("GV_RestoreOptions *")
    lib.gv_restore_options_init(c_options)
    if options:
        c_options.overwrite = 1 if options.overwrite else 0
        c_options.verify_checksum = 1 if options.verify_checksum else 0
        if options.decryption_key:
            c_options.decryption_key = _cstr(options.decryption_key, keep)
    return c_options


def backup_create(db: Database, backup_path: str, options: BackupOptions | None = None) -> BackupResult:
    """Create a backup of a database."""
    c_options = ffi.new("GV_BackupOptions *")
    lib.gv_backup_options_init(c_options)
    if options:
        c_options.compression = int(options.compression)
        c_options.include_wal = 1 if options.include_wal else 0
        c_options.include_metadata = 1 if options.include_metadata else 0
        c_options.verify_after = 1 if options.verify_after else 0
        if options.encryption_key:
            _enc_key = ffi.new("char[]", options.encryption_key.encode())
            c_options.encryption_key = _enc_key
    result = lib.gv_backup_create(db._db, backup_path.encode(), c_options, ffi.NULL, ffi.NULL)
    return _take_backup_result(result, "Backup creation failed")


def backup_restore(backup_path: str, db_path: str, options: RestoreOptions | None = None) -> BackupResult:
    """Restore a database from backup."""
    keep: list = []
    c_options = _restore_options(options, keep)
    result = lib.gv_backup_restore(backup_path.encode(), db_path.encode(), c_options, ffi.NULL, ffi.NULL)
    return _take_backup_result(result, "Restore failed")


def backup_restore_to_db(backup_path: str, options: RestoreOptions | None = None) -> Database:
    """Restore backup directly to an in-memory database."""
    keep: list = []
    c_options = _restore_options(options, keep)
    db_ptr = ffi.new("GV_Database **")
    result = lib.gv_backup_restore_to_db(backup_path.encode(), c_options, db_ptr)
    if result == ffi.NULL or not result.success:
        err = ffi.string(result.error_message).decode("utf-8") if result and result.error_message != ffi.NULL else "Unknown error"
        if result:
            lib.gv_backup_result_free(result)
        raise RuntimeError(f"Restore to DB failed: {err}")
    lib.gv_backup_result_free(result)
    if db_ptr[0] == ffi.NULL:
        raise RuntimeError("Restored database is NULL")
    dim = int(lib.gv_database_dimension(db_ptr[0]))
    return Database(db_ptr[0], dim)


def backup_read_header(backup_path: str) -> BackupHeader:
    """Read backup header without full restore."""
    header = ffi.new("GV_BackupHeader *")
    if lib.gv_backup_read_header(backup_path.encode(), header) != 0:
        raise RuntimeError("Failed to read backup header")
    return BackupHeader(
        version=header.version,
        flags=header.flags,
        created_at=header.created_at,
        vector_count=header.vector_count,
        dimension=header.dimension,
        index_type=header.index_type,
        original_size=header.original_size,
        compressed_size=header.compressed_size,
        checksum=ffi.string(header.checksum).decode("utf-8"),
    )


def backup_verify(backup_path: str, decryption_key: str | None = None) -> BackupResult:
    """Verify backup integrity."""
    key = decryption_key.encode() if decryption_key else ffi.NULL
    result = lib.gv_backup_verify(backup_path.encode(), key)
    return _take_backup_result(result, "Backup verification failed")


class ShardState(IntEnum):
    ACTIVE = 0
    READONLY = 1
    MIGRATING = 2
    OFFLINE = 3


class ShardStrategy(IntEnum):
    HASH = 0
    RANGE = 1
    CONSISTENT = 2


@dataclass(frozen=True)
class ShardInfo:
    shard_id: int
    node_address: str
    state: ShardState
    vector_count: int
    capacity: int
    replica_count: int
    last_heartbeat: int


@dataclass
class ShardConfig:
    shard_count: int = 4
    virtual_nodes: int = 150
    strategy: ShardStrategy = ShardStrategy.CONSISTENT
    replication_factor: int = 3


class ShardManager(_Closeable):
    """Shard manager for distributed GigaVector."""

    _mgr: CData
    _closed: bool

    def __init__(self, config: ShardConfig | None = None) -> None:
        c_config = ffi.new("GV_ShardConfig *")
        lib.gv_shard_config_init(c_config)
        if config:
            c_config.shard_count = config.shard_count
            c_config.virtual_nodes = config.virtual_nodes
            c_config.strategy = int(config.strategy)
            c_config.replication_factor = config.replication_factor
        self._mgr = lib.gv_shard_manager_create(c_config)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create shard manager")
        self._closed = False
        self._owned = True

    def close(self) -> None:
        if not self._closed and self._mgr != ffi.NULL:
            if getattr(self, "_owned", True):
                lib.gv_shard_manager_destroy(self._mgr)
            self._mgr = ffi.NULL
            self._closed = True

    def add_shard(self, shard_id: int, node_address: str) -> None:
        if lib.gv_shard_add(self._mgr, shard_id, node_address.encode()) != 0:
            raise RuntimeError("Failed to add shard")

    def remove_shard(self, shard_id: int) -> None:
        if lib.gv_shard_remove(self._mgr, shard_id) != 0:
            raise RuntimeError("Failed to remove shard")
        _depend(self, shard_id, None)

    def get_shard_for_vector(self, vector_id: int) -> int:
        return int(lib.gv_shard_for_vector(self._mgr, vector_id))

    def get_shard_for_key(self, key: str | bytes) -> int:
        if isinstance(key, str):
            key = key.encode()
        return int(lib.gv_shard_for_key(self._mgr, key, len(key)))

    def get_local_db_handle(self, shard_id: int) -> CData | None:
        """Return the raw C database handle attached to a shard (non-owning)."""
        db = lib.gv_shard_get_local_db(self._mgr, shard_id)
        return db if db != ffi.NULL else None

    def get_info(self, shard_id: int) -> ShardInfo:
        info = ffi.new("GV_ShardInfo *")
        if lib.gv_shard_get_info(self._mgr, shard_id, info) != 0:
            raise RuntimeError("Failed to get shard info")
        return ShardInfo(
            shard_id=info.shard_id,
            node_address=_str(info.node_address),
            state=ShardState(info.state),
            vector_count=info.vector_count,
            capacity=info.capacity,
            replica_count=info.replica_count,
            last_heartbeat=info.last_heartbeat,
        )

    def list_shards(self) -> list[ShardInfo]:
        shards_ptr = ffi.new("GV_ShardInfo **")
        count_ptr = ffi.new("size_t *")
        if lib.gv_shard_list(self._mgr, shards_ptr, count_ptr) != 0:
            raise RuntimeError("Failed to list shards")
        result = []
        for i in range(count_ptr[0]):
            s = shards_ptr[0][i]
            result.append(ShardInfo(
                shard_id=s.shard_id,
                node_address=_str(s.node_address),
                state=ShardState(s.state),
                vector_count=s.vector_count,
                capacity=s.capacity,
                replica_count=s.replica_count,
                last_heartbeat=s.last_heartbeat,
            ))
        lib.gv_shard_free_list(shards_ptr[0], count_ptr[0])
        return result

    def set_state(self, shard_id: int, state: ShardState) -> None:
        if lib.gv_shard_set_state(self._mgr, shard_id, int(state)) != 0:
            raise RuntimeError("Failed to set shard state")

    def rebalance_start(self) -> None:
        """Start C-level shard rebalancing between attached local databases."""
        if lib.gv_shard_rebalance_start(self._mgr) != 0:
            raise RuntimeError("Failed to start rebalancing")

    def rebalance_status(self) -> tuple[bool, float]:
        progress = ffi.new("double *")
        status = lib.gv_shard_rebalance_status(self._mgr, progress)
        return (status == 1, float(progress[0]))

    def rebalance_cancel(self) -> None:
        if lib.gv_shard_rebalance_cancel(self._mgr) != 0:
            raise RuntimeError("Failed to cancel rebalancing")

    def attach_local(self, shard_id: int, db: Database) -> None:
        if lib.gv_shard_attach_local(self._mgr, shard_id, db._db) != 0:
            raise RuntimeError("Failed to attach local database")
        _depend(self, shard_id, db)

    def migrate_vectors(self, from_shard: int, to_shard: int, count: int = 1) -> int:
        """Migrate vectors between attached local shard databases."""
        rc = lib.gv_shard_migrate_vectors(self._mgr, from_shard, to_shard, count)
        if rc < 0:
            raise RuntimeError(
                f"gv_shard_migrate_vectors failed (from={from_shard}, to={to_shard})"
            )
        return int(rc)

    def migrate_vector_at(
        self, from_shard: int, to_shard: int, vector_index: int,
    ) -> int:
        """Migrate one vector by index; returns new index on destination."""
        out = ffi.new("size_t *")
        rc = lib.gv_shard_migrate_vector_at(
            self._mgr, from_shard, to_shard, vector_index, out,
        )
        if rc != 0:
            raise RuntimeError(
                f"gv_shard_migrate_vector_at failed (from={from_shard}, "
                f"to={to_shard}, index={vector_index})"
            )
        return int(out[0])

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ReplicationRole(IntEnum):
    LEADER = 0
    FOLLOWER = 1
    CANDIDATE = 2


class ReplicationState(IntEnum):
    SYNCING = 0
    STREAMING = 1
    LAGGING = 2
    DISCONNECTED = 3


@dataclass(frozen=True)
class ReplicaInfo:
    node_id: str
    address: str
    role: ReplicationRole
    state: ReplicationState
    last_wal_position: int
    lag_entries: int
    last_heartbeat: int


@dataclass(frozen=True)
class ReplicationStats:
    role: ReplicationRole
    term: int
    leader_id: str | None
    follower_count: int
    wal_position: int
    commit_position: int
    bytes_replicated: int


@dataclass
class ReplicationConfig:
    node_id: str = ""
    listen_address: str = ""
    leader_address: str | None = None
    sync_interval_ms: int = 100
    election_timeout_ms: int = 5000
    heartbeat_interval_ms: int = 1000
    max_lag_entries: int = 10000
    secret: str | None = None
    allow_unauthenticated: bool = False


class ReplicationManager(_Closeable):
    """Replication manager for high availability."""

    _mgr: CData
    _closed: bool

    def __init__(self, db: Database, config: ReplicationConfig) -> None:
        c_config = ffi.new("GV_ReplicationConfig *")
        lib.gv_replication_config_init(c_config)
        self._node_id = ffi.new("char[]", config.node_id.encode())
        self._listen_address = ffi.new("char[]", config.listen_address.encode())
        self._leader_address = None
        c_config.node_id = self._node_id
        c_config.listen_address = self._listen_address
        if config.leader_address:
            self._leader_address = ffi.new("char[]", config.leader_address.encode())
            c_config.leader_address = self._leader_address
        else:
            c_config.leader_address = ffi.NULL
        c_config.sync_interval_ms = config.sync_interval_ms
        c_config.election_timeout_ms = config.election_timeout_ms
        c_config.heartbeat_interval_ms = config.heartbeat_interval_ms
        c_config.max_lag_entries = config.max_lag_entries
        self._secret = ffi.new("char[]", config.secret.encode()) if config.secret else None
        c_config.secret = self._secret if self._secret is not None else ffi.NULL
        c_config.allow_unauthenticated = 1 if config.allow_unauthenticated else 0
        self._mgr = lib.gv_replication_create(db._db, c_config)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create replication manager")
        self._closed = False
        self._leader_db = db
        _depend(self, "leader", db)

    def close(self) -> None:
        if not self._closed and self._mgr != ffi.NULL:
            handle, self._mgr = self._mgr, ffi.NULL
            self._closed = True
            lib.gv_replication_destroy(handle)

    def start(self) -> None:
        if lib.gv_replication_start(self._mgr) != 0:
            raise RuntimeError("Failed to start replication")

    def stop(self) -> None:
        if lib.gv_replication_stop(self._mgr) != 0:
            raise RuntimeError("Failed to stop replication")

    def get_role(self) -> ReplicationRole:
        return ReplicationRole(lib.gv_replication_get_role(self._mgr))

    def step_down(self) -> None:
        if lib.gv_replication_step_down(self._mgr) != 0:
            raise RuntimeError("Failed to step down")

    def request_leadership(self) -> None:
        if lib.gv_replication_request_leadership(self._mgr) != 0:
            raise RuntimeError("Failed to request leadership")

    def add_follower(self, node_id: str, address: str) -> None:
        if lib.gv_replication_add_follower(self._mgr, node_id.encode(), address.encode()) != 0:
            raise RuntimeError("Failed to add follower")

    def remove_follower(self, node_id: str) -> None:
        """Remove a follower, waiting until every read routed to it is closed or collected."""
        if lib.gv_replication_remove_follower(self._mgr, node_id.encode()) != 0:
            raise RuntimeError("Failed to remove follower")
        _depend(self, (node_id, "db"), None)
        _depend(self, (node_id, "memory"), None)

    def list_replicas(self) -> list[ReplicaInfo]:
        replicas_ptr = ffi.new("GV_ReplicaInfo **")
        count_ptr = ffi.new("size_t *")
        if lib.gv_replication_list_replicas(self._mgr, replicas_ptr, count_ptr) != 0:
            raise RuntimeError("Failed to list replicas")
        result = []
        for i in range(count_ptr[0]):
            r = replicas_ptr[0][i]
            result.append(ReplicaInfo(
                node_id=_str(r.node_id),
                address=_str(r.address),
                role=ReplicationRole(r.role),
                state=ReplicationState(r.state),
                last_wal_position=r.last_wal_position,
                lag_entries=r.lag_entries,
                last_heartbeat=r.last_heartbeat,
            ))
        lib.gv_replication_free_replicas(replicas_ptr[0], count_ptr[0])
        return result

    def leader_append_wal(self, entry_delta: int, byte_delta: int = 0) -> None:
        """Advance leader WAL position after durable writes (embedded coordinator)."""
        if entry_delta < 0 or byte_delta < 0:
            raise ValueError("entry_delta and byte_delta must be non-negative")
        if lib.gv_replication_leader_append_wal(
            self._mgr, int(entry_delta), int(byte_delta)
        ) != 0:
            raise RuntimeError("leader_append_wal failed (not leader or invalid manager)")

    def sync_commit(self, timeout_ms: int = 5000) -> None:
        if lib.gv_replication_sync_commit(self._mgr, timeout_ms) != 0:
            raise RuntimeError("Sync commit failed")

    def get_lag(self) -> int:
        return int(lib.gv_replication_get_lag(self._mgr))

    def wait_sync(self, max_lag: int = 0, timeout_ms: int = 5000) -> None:
        if lib.gv_replication_wait_sync(self._mgr, max_lag, timeout_ms) != 0:
            raise RuntimeError("Wait sync failed")

    def get_stats(self) -> ReplicationStats:
        stats = ffi.new("GV_ReplicationStats *")
        if lib.gv_replication_get_stats(self._mgr, stats) != 0:
            raise RuntimeError("Failed to get replication stats")
        result = ReplicationStats(
            role=ReplicationRole(stats.role),
            term=stats.term,
            leader_id=_str(stats.leader_id, None),
            follower_count=stats.follower_count,
            wal_position=stats.wal_position,
            commit_position=stats.commit_position,
            bytes_replicated=stats.bytes_replicated,
        )
        lib.gv_replication_free_stats(stats)
        return result

    def is_healthy(self) -> bool:
        return lib.gv_replication_is_healthy(self._mgr) == 1

    def set_read_policy(self, policy: ReadPolicy) -> None:
        if lib.gv_replication_set_read_policy(self._mgr, int(policy)) != 0:
            raise RuntimeError("Failed to set read policy")

    def get_read_policy(self) -> ReadPolicy:
        return ReadPolicy(lib.gv_replication_get_read_policy(self._mgr))

    @property
    def leader_db(self) -> Database:
        """Primary database handle passed at construction."""
        return self._leader_db

    def route_read_db(self) -> Database:
        """Return a non-owning Database wrapper for read routing; close it when the reads are done."""
        handle = self.route_read()
        db = Database.borrow(handle, self._leader_db.dimension)
        _depend(db, "owner", next(p for p in self._parents.values() if isinstance(p, Database) and p._db == handle))
        return db

    def route_read(self) -> CData:
        """Return non-owning C database handle for read routing; its follower is released when it is collected."""
        manager, release_read = weakref.ref(self), lib.gv_replication_release_read

        def release(db: CData) -> None:
            mgr = manager()
            if mgr is not None and mgr._mgr != ffi.NULL:
                release_read(mgr._mgr, db)

        db = lib.gv_replication_route_read(self._mgr)
        if db == ffi.NULL:
            raise RuntimeError("No database available for read routing")
        return ffi.gc(db, release)

    def register_follower_db(self, node_id: str, db: Database) -> None:
        if lib.gv_replication_register_follower_db(self._mgr, node_id.encode(), db._db) != 0:
            raise RuntimeError(f"Failed to register follower db for {node_id}")
        _depend(self, (node_id, "db"), db)

    def register_follower_memory(self, node_id: str, memory: MemoryLayer) -> None:
        if lib.gv_replication_register_follower_memory(
            self._mgr, node_id.encode(), memory._layer,
        ) != 0:
            raise RuntimeError(f"Failed to register follower memory for {node_id}")
        _depend(self, (node_id, "memory"), memory)

    def route_read_memory(self, leader_memory: MemoryLayer) -> MemoryLayer:
        """Return follower memory when read routing selects a replica, else leader."""
        layer = lib.gv_replication_route_read_memory(self._mgr)
        if layer == ffi.NULL:
            return leader_memory
        memory = MemoryLayer.borrow(layer, self._leader_db)
        _depend(memory, "owner", next(p for p in self._parents.values()
                                      if isinstance(p, MemoryLayer) and p._layer == layer))
        return memory

    def set_max_read_lag(self, max_lag: int) -> None:
        if lib.gv_replication_set_max_read_lag(self._mgr, max_lag) != 0:
            raise RuntimeError("Failed to set max read lag")

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NodeRole(IntEnum):
    COORDINATOR = 0
    DATA = 1
    QUERY = 2


class NodeState(IntEnum):
    JOINING = 0
    ACTIVE = 1
    LEAVING = 2
    DEAD = 3


@dataclass(frozen=True)
class NodeInfo:
    node_id: str
    address: str
    role: NodeRole
    state: NodeState
    shard_ids: list[int]
    last_heartbeat: int
    load: float


@dataclass(frozen=True)
class ClusterStats:
    total_nodes: int
    active_nodes: int
    total_shards: int
    total_vectors: int
    avg_load: float


@dataclass
class ClusterConfig:
    node_id: str = ""
    listen_address: str = ""
    seed_nodes: str = ""
    role: NodeRole = NodeRole.DATA
    heartbeat_interval_ms: int = 1000
    failure_timeout_ms: int = 5000
    secret: str | None = None
    allow_unauthenticated: bool = False


class Cluster(_Closeable):
    """Cluster manager for distributed GigaVector."""

    _cluster: CData
    _closed: bool

    def __init__(self, config: ClusterConfig) -> None:
        c_config = ffi.new("GV_ClusterConfig *")
        lib.gv_cluster_config_init(c_config)
        self._node_id = ffi.new("char[]", config.node_id.encode())
        self._listen_address = ffi.new("char[]", config.listen_address.encode())
        self._seed_nodes = ffi.new("char[]", config.seed_nodes.encode())
        c_config.node_id = self._node_id
        c_config.listen_address = self._listen_address
        c_config.seed_nodes = self._seed_nodes
        c_config.role = int(config.role)
        c_config.heartbeat_interval_ms = config.heartbeat_interval_ms
        c_config.failure_timeout_ms = config.failure_timeout_ms
        c_config.allow_unauthenticated = 1 if config.allow_unauthenticated else 0
        self._cluster = lib.gv_cluster_create(c_config)
        if self._cluster == ffi.NULL:
            raise RuntimeError("Failed to create cluster")
        self._closed = False
        if config.secret and lib.gv_cluster_set_secret(self._cluster, config.secret.encode()) != 0:
            self.close()
            raise RuntimeError("Failed to set cluster secret")

    def close(self) -> None:
        if not self._closed and self._cluster != ffi.NULL:
            _close_dependents(self)
            lib.gv_cluster_destroy(self._cluster)
            self._cluster = ffi.NULL
            self._closed = True

    def start(self) -> None:
        if lib.gv_cluster_start(self._cluster) != 0:
            raise RuntimeError("Failed to start cluster")

    def stop(self) -> None:
        if lib.gv_cluster_stop(self._cluster) != 0:
            raise RuntimeError("Failed to stop cluster")

    def get_local_node(self) -> NodeInfo:
        info = ffi.new("GV_NodeInfo *")
        if lib.gv_cluster_get_local_node(self._cluster, info) != 0:
            raise RuntimeError("Failed to get local node info")
        shard_ids = [int(info.shard_ids[i]) for i in range(info.shard_count)] if info.shard_ids else []
        result = NodeInfo(
            node_id=_str(info.node_id),
            address=_str(info.address),
            role=NodeRole(info.role),
            state=NodeState(info.state),
            shard_ids=shard_ids,
            last_heartbeat=info.last_heartbeat,
            load=info.load,
        )
        lib.gv_cluster_free_node_info(info)
        return result

    def list_nodes(self) -> list[NodeInfo]:
        nodes_ptr = ffi.new("GV_NodeInfo **")
        count_ptr = ffi.new("size_t *")
        if lib.gv_cluster_list_nodes(self._cluster, nodes_ptr, count_ptr) != 0:
            raise RuntimeError("Failed to list nodes")
        result = []
        for i in range(count_ptr[0]):
            n = nodes_ptr[0][i]
            shard_ids = [int(n.shard_ids[j]) for j in range(n.shard_count)] if n.shard_ids else []
            result.append(NodeInfo(
                node_id=_str(n.node_id),
                address=_str(n.address),
                role=NodeRole(n.role),
                state=NodeState(n.state),
                shard_ids=shard_ids,
                last_heartbeat=n.last_heartbeat,
                load=n.load,
            ))
        lib.gv_cluster_free_node_list(nodes_ptr[0], count_ptr[0])
        return result

    def get_stats(self) -> ClusterStats:
        stats = ffi.new("GV_ClusterStats *")
        if lib.gv_cluster_get_stats(self._cluster, stats) != 0:
            raise RuntimeError("Failed to get cluster stats")
        return ClusterStats(
            total_nodes=stats.total_nodes,
            active_nodes=stats.active_nodes,
            total_shards=stats.total_shards,
            total_vectors=stats.total_vectors,
            avg_load=stats.avg_load,
        )

    def is_healthy(self) -> bool:
        return lib.gv_cluster_is_healthy(self._cluster) == 1

    def wait_ready(self, timeout_ms: int = 30000) -> None:
        if lib.gv_cluster_wait_ready(self._cluster, timeout_ms) != 0:
            raise RuntimeError("Cluster not ready within timeout")

    def get_shard_manager(self) -> ShardManager:
        mgr = lib.gv_cluster_get_shard_manager(self._cluster)
        if mgr == ffi.NULL:
            raise RuntimeError("Cluster has no shard manager")
        sm = ShardManager.__new__(ShardManager)
        sm._mgr = mgr
        sm._closed = False
        sm._owned = False
        _depend(sm, "cluster", self)
        return sm

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NSIndexType(IntEnum):
    KDTREE = 0
    HNSW = 1
    IVFPQ = 2
    SPARSE = 3
    FLAT = 4
    IVFFLAT = 5
    PQ = 6
    LSH = 7
    IVFSQ8 = 8
    IVFTURBOQUANT = 9
    DISKANN = 10
    IVFDISK = 11
    RABITQ = 12


@dataclass(frozen=True)
class NamespaceInfo:
    name: str
    dimension: int
    index_type: NSIndexType
    vector_count: int
    memory_bytes: int
    created_at: int
    last_modified: int


@dataclass
class NamespaceConfig:
    name: str
    dimension: int
    index_type: NSIndexType = NSIndexType.HNSW
    max_vectors: int = 0
    max_memory_bytes: int = 0


class Namespace(_Closeable):
    """A single namespace within the namespace manager."""

    _ns: CData
    _dimension: int

    def __init__(self, handle: CData, dimension: int, manager: "NamespaceManager | None" = None) -> None:
        self._ns = handle
        self._dimension = dimension
        self._manager = manager

    def close(self) -> None:
        """Release the reference taken by NamespaceManager.get()/create()."""
        handle, self._ns = self._ns, ffi.NULL
        if handle != ffi.NULL:
            _close_dependents(self)
            lib.gv_namespace_release(handle)
            if self._manager is not None:
                self._manager._handles.discard(self)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _handle(self) -> CData:
        if self._ns == ffi.NULL:
            raise RuntimeError("namespace handle is closed")
        return self._ns

    def database(self) -> Database:
        """The namespace's database, with the full Database API. Closing this handle closes it."""
        db = Database.borrow(lib.gv_namespace_get_db(self._handle()), self._dimension)
        _depend(db, "namespace", self)
        return db

    def add_vector(self, data: Sequence[float], metadata: dict[str, str] | None = None) -> None:
        if len(data) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(data)}")
        vec_buf = ffi.new("float[]", list(data))
        if metadata:
            _ka: list = []
            n = len(metadata)
            keys_arr = ffi.new("char*[]", n)
            vals_arr = ffi.new("char*[]", n)
            for i, (k, v) in enumerate(metadata.items()):
                keys_arr[i] = _cstr(k, _ka)
                vals_arr[i] = _cstr(v, _ka)
            if lib.gv_namespace_add_vector_with_metadata(self._handle(), vec_buf, self._dimension, keys_arr, vals_arr, n) != 0:
                raise RuntimeError("Failed to add vector with metadata")
        else:
            if lib.gv_namespace_add_vector(self._handle(), vec_buf, self._dimension) != 0:
                raise RuntimeError("Failed to add vector")

    def search(self, query: Sequence[float], k: int, distance: DistanceType = DistanceType.COSINE) -> list[SearchHit]:
        if len(query) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(query)}")
        query_buf = ffi.new("float[]", list(query))
        results = ffi.new("GV_SearchResult[]", k)
        n = lib.gv_namespace_search(self._handle(), query_buf, k, results, int(distance))
        if n < 0:
            raise RuntimeError("Namespace search failed")
        out = [SearchHit(distance=float(results[i].distance), vector=_copy_vector(results[i].vector), id=int(results[i].id)) for i in range(n)]
        lib.gv_search_results_free(results, n)
        return out

    def delete_vector(self, index: int) -> None:
        if lib.gv_namespace_delete_vector(self._handle(), index) != 0:
            raise RuntimeError("Failed to delete vector")

    @property
    def count(self) -> int:
        return int(lib.gv_namespace_count(self._handle()))

    def save(self) -> None:
        if lib.gv_namespace_save(self._handle()) != 0:
            raise RuntimeError("Failed to save namespace")

    def get_info(self) -> NamespaceInfo:
        info = ffi.new("GV_NamespaceInfo *")
        if lib.gv_namespace_get_info(self._handle(), info) != 0:
            raise RuntimeError("Failed to get namespace info")
        result = NamespaceInfo(
            name=_str(info.name),
            dimension=info.dimension,
            index_type=NSIndexType(info.index_type),
            vector_count=info.vector_count,
            memory_bytes=info.memory_bytes,
            created_at=info.created_at,
            last_modified=info.last_modified,
        )
        lib.gv_namespace_free_info(info)
        return result


class NamespaceManager(_Closeable):
    """Manager for multiple namespaces."""

    _mgr: CData
    _closed: bool

    def __init__(self, base_path: str | None = None) -> None:
        path = base_path.encode() if base_path else ffi.NULL
        self._mgr = lib.gv_namespace_manager_create(path)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create namespace manager")
        self._closed = False
        self._handles: weakref.WeakSet[Namespace] = weakref.WeakSet()

    def close(self) -> None:
        if not self._closed and self._mgr != ffi.NULL:
            for ns in list(self._handles):
                ns.close()
            lib.gv_namespace_manager_destroy(self._mgr)
            self._mgr = ffi.NULL
            self._closed = True

    def create(self, config: NamespaceConfig) -> Namespace:
        c_config = ffi.new("GV_NamespaceConfig *")
        lib.gv_namespace_config_init(c_config)
        name_bytes = ffi.new("char[]", config.name.encode())
        c_config.name = name_bytes
        c_config.dimension = config.dimension
        c_config.index_type = int(config.index_type)
        c_config.max_vectors = config.max_vectors
        c_config.max_memory_bytes = config.max_memory_bytes
        if lib.gv_namespace_create(self._mgr, c_config) == ffi.NULL:
            raise RuntimeError("Failed to create namespace")
        ns = self.get(config.name)
        if ns is None:
            raise RuntimeError("Namespace vanished right after creation")
        return ns

    def get(self, name: str) -> Namespace | None:
        """Acquire a reference to namespace *name*; it stays valid across a concurrent delete until closed."""
        if self._closed:
            raise RuntimeError("namespace manager is closed")
        ns = lib.gv_namespace_acquire(self._mgr, name.encode())
        if ns == ffi.NULL:
            return None
        dim = 0
        info = ffi.new("GV_NamespaceInfo *")
        if lib.gv_namespace_get_info(ns, info) == 0:
            dim = info.dimension
            lib.gv_namespace_free_info(info)
        handle = Namespace(ns, dim, self)
        self._handles.add(handle)
        return handle

    def delete(self, name: str) -> None:
        if lib.gv_namespace_delete(self._mgr, name.encode()) != 0:
            raise RuntimeError("Failed to delete namespace")

    def list(self) -> list[str]:
        names_ptr = ffi.new("char ***")
        count_ptr = ffi.new("size_t *")
        if lib.gv_namespace_list(self._mgr, names_ptr, count_ptr) != 0:
            raise RuntimeError("Failed to list namespaces")
        result = []
        for i in range(count_ptr[0]):
            result.append(ffi.string(names_ptr[0][i]).decode("utf-8"))
            lib.gv_free(names_ptr[0][i])
        lib.gv_free(names_ptr[0])
        return result

    def exists(self, name: str) -> bool:
        return lib.gv_namespace_exists(self._mgr, name.encode()) == 1

    def save_all(self) -> None:
        if lib.gv_namespace_manager_save_all(self._mgr) != 0:
            raise RuntimeError("Failed to save all namespaces")

    def load_all(self) -> int:
        n = lib.gv_namespace_manager_load_all(self._mgr)
        if n < 0:
            raise RuntimeError("Failed to load namespaces")
        return n


@dataclass(frozen=True)
class TTLStats:
    total_vectors_with_ttl: int
    total_expired: int
    next_expiration_time: int
    last_cleanup_time: int


@dataclass
class TTLConfig:
    default_ttl_seconds: int = 0
    cleanup_interval_seconds: int = 60
    lazy_expiration: bool = True
    max_expired_per_cleanup: int = 1000


class TTLManager(_Closeable):
    """TTL manager for automatic data expiration."""

    _mgr: CData
    _closed: bool

    def __init__(self, config: TTLConfig | None = None) -> None:
        c_config = ffi.new("GV_TTLConfig *")
        lib.gv_ttl_config_init(c_config)
        if config:
            c_config.default_ttl_seconds = config.default_ttl_seconds
            c_config.cleanup_interval_seconds = config.cleanup_interval_seconds
            c_config.lazy_expiration = 1 if config.lazy_expiration else 0
            c_config.max_expired_per_cleanup = config.max_expired_per_cleanup
        self._mgr = lib.gv_ttl_create(c_config)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create TTL manager")
        self._closed = False

    def close(self) -> None:
        if not self._closed and self._mgr != ffi.NULL:
            lib.gv_ttl_destroy(self._mgr)
            self._mgr = ffi.NULL
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def bind_database(self, db: Database) -> None:
        """Track *db*'s rows (default TTL for new rows; background cleanup when lazy_expiration is off)."""
        if lib.gv_ttl_bind_database(self._mgr, db._db) != 0:
            raise RuntimeError("Failed to bind TTL manager to database")
        _depend(self, "bound", db)

    def save(self, path: str) -> None:
        if lib.gv_ttl_save(self._mgr, path.encode()) != 0:
            raise RuntimeError(f"Failed to save TTL state to {path}")

    def load(self, path: str) -> None:
        if lib.gv_ttl_load(self._mgr, path.encode()) != 0:
            raise RuntimeError(f"Failed to load TTL state from {path}")

    def set(self, vector_index: int, ttl_seconds: int) -> None:
        if lib.gv_ttl_set(self._mgr, vector_index, ttl_seconds) != 0:
            raise RuntimeError("Failed to set TTL")

    def set_absolute(self, vector_index: int, expire_at_unix: int) -> None:
        if lib.gv_ttl_set_absolute(self._mgr, vector_index, expire_at_unix) != 0:
            raise RuntimeError("Failed to set absolute TTL")

    def get(self, vector_index: int) -> int:
        expire_at = ffi.new("uint64_t *")
        if lib.gv_ttl_get(self._mgr, vector_index, expire_at) != 0:
            raise RuntimeError("Failed to get TTL")
        return int(expire_at[0])

    def remove(self, vector_index: int) -> None:
        if lib.gv_ttl_remove(self._mgr, vector_index) != 0:
            raise RuntimeError("Failed to remove TTL")

    def is_expired(self, vector_index: int) -> bool:
        return lib.gv_ttl_is_expired(self._mgr, vector_index) == 1

    def get_remaining(self, vector_index: int) -> int:
        remaining = ffi.new("uint64_t *")
        if lib.gv_ttl_get_remaining(self._mgr, vector_index, remaining) != 0:
            raise RuntimeError("Failed to get remaining TTL")
        return int(remaining[0])

    def cleanup_expired(self, db: Database) -> int:
        n = lib.gv_ttl_cleanup_expired(self._mgr, db._db)
        if n < 0:
            raise RuntimeError("Failed to cleanup expired")
        return n

    def start_background_cleanup(self, db: Database) -> None:
        if lib.gv_ttl_start_background_cleanup(self._mgr, db._db) != 0:
            raise RuntimeError("Failed to start background cleanup")
        _depend(self, "cleanup", db)

    def stop_background_cleanup(self) -> None:
        lib.gv_ttl_stop_background_cleanup(self._mgr)
        _depend(self, "cleanup", None)

    def is_background_cleanup_running(self) -> bool:
        return lib.gv_ttl_is_background_cleanup_running(self._mgr) == 1

    def get_stats(self) -> TTLStats:
        stats = ffi.new("GV_TTLStats *")
        if lib.gv_ttl_get_stats(self._mgr, stats) != 0:
            raise RuntimeError("Failed to get TTL stats")
        return TTLStats(
            total_vectors_with_ttl=stats.total_vectors_with_ttl,
            total_expired=stats.total_expired,
            next_expiration_time=stats.next_expiration_time,
            last_cleanup_time=stats.last_cleanup_time,
        )


@dataclass(frozen=True)
class BM25Result:
    doc_id: int
    score: float


@dataclass(frozen=True)
class BM25Stats:
    total_documents: int
    total_terms: int
    total_postings: int
    avg_document_length: float
    memory_bytes: int


@dataclass
class BM25Config:
    k1: float = 1.2
    b: float = 0.75


class BM25Index(_Closeable):
    """BM25 full-text search index."""

    _index: CData
    _closed: bool

    def __init__(self, config: BM25Config | None = None) -> None:
        c_config = ffi.new("GV_BM25Config *")
        lib.gv_bm25_config_init(c_config)
        if config:
            c_config.k1 = config.k1
            c_config.b = config.b
        self._index = lib.gv_bm25_create(c_config)
        if self._index == ffi.NULL:
            raise RuntimeError("Failed to create BM25 index")
        self._closed = False

    def close(self) -> None:
        if not self._closed and self._index != ffi.NULL:
            _close_dependents(self)
            lib.gv_bm25_destroy(self._index)
            self._index = ffi.NULL
            self._closed = True

    def add_document(self, doc_id: int, text: str) -> None:
        if lib.gv_bm25_add_document(self._index, doc_id, text.encode()) != 0:
            raise RuntimeError("Failed to add document")

    def remove_document(self, doc_id: int) -> None:
        if lib.gv_bm25_remove_document(self._index, doc_id) != 0:
            raise RuntimeError("Failed to remove document")

    def update_document(self, doc_id: int, text: str) -> None:
        if lib.gv_bm25_update_document(self._index, doc_id, text.encode()) != 0:
            raise RuntimeError("Failed to update document")

    def search(self, query: str, k: int) -> list[BM25Result]:
        results = ffi.new("GV_BM25Result[]", k)
        n = lib.gv_bm25_search(self._index, query.encode(), k, results)
        if n < 0:
            raise RuntimeError("BM25 search failed")
        return [BM25Result(doc_id=int(results[i].doc_id), score=float(results[i].score)) for i in range(n)]

    def score_document(self, doc_id: int, query: str) -> float:
        score = ffi.new("double *")
        if lib.gv_bm25_score_document(self._index, doc_id, query.encode(), score) != 0:
            raise RuntimeError("Failed to score document")
        return float(score[0])

    def get_stats(self) -> BM25Stats:
        stats = ffi.new("GV_BM25Stats *")
        if lib.gv_bm25_get_stats(self._index, stats) != 0:
            raise RuntimeError("Failed to get BM25 stats")
        return BM25Stats(
            total_documents=stats.total_documents,
            total_terms=stats.total_terms,
            total_postings=stats.total_postings,
            avg_document_length=stats.avg_document_length,
            memory_bytes=stats.memory_bytes,
        )

    def get_doc_freq(self, term: str) -> int:
        return int(lib.gv_bm25_get_doc_freq(self._index, term.encode()))

    def has_document(self, doc_id: int) -> bool:
        return lib.gv_bm25_has_document(self._index, doc_id) == 1

    def save(self, filepath: str) -> None:
        if lib.gv_bm25_save(self._index, filepath.encode()) != 0:
            raise RuntimeError("Failed to save BM25 index")

    @classmethod
    def load(cls, filepath: str) -> "BM25Index":
        index = lib.gv_bm25_load(filepath.encode())
        if index == ffi.NULL:
            raise RuntimeError("Failed to load BM25 index")
        obj = cls.__new__(cls)
        obj._index = index
        obj._closed = False
        return obj


class FusionType(IntEnum):
    LINEAR = 0
    RRF = 1
    WEIGHTED_RRF = 2
    DBSF = 3


@dataclass(frozen=True)
class HybridResult:
    vector_index: int
    combined_score: float
    vector_score: float
    text_score: float
    vector_rank: int
    text_rank: int


@dataclass(frozen=True)
class HybridStats:
    vector_candidates: int
    text_candidates: int
    unique_candidates: int
    vector_search_time_ms: float
    text_search_time_ms: float
    fusion_time_ms: float
    total_time_ms: float


@dataclass
class HybridConfig:
    fusion_type: FusionType = FusionType.LINEAR
    vector_weight: float = 0.5
    text_weight: float = 0.5
    rrf_k: float = 60.0
    distance_type: DistanceType = DistanceType.COSINE
    prefetch_k: int = 0


def _hybrid_config(config: HybridConfig | None) -> CData:
    """GV_HybridConfig for ``config``, or the defaults."""
    c_config = ffi.new("GV_HybridConfig *")
    lib.gv_hybrid_config_init(c_config)
    if config:
        c_config.fusion_type = int(config.fusion_type)
        c_config.vector_weight = config.vector_weight
        c_config.text_weight = config.text_weight
        c_config.rrf_k = config.rrf_k
        c_config.distance_type = int(config.distance_type)
        c_config.prefetch_k = config.prefetch_k
    return c_config


def _hybrid_results(results: CData, n: int) -> list[HybridResult]:
    return [HybridResult(
        vector_index=int(r.vector_index),
        combined_score=float(r.combined_score),
        vector_score=float(r.vector_score),
        text_score=float(r.text_score),
        vector_rank=int(r.vector_rank),
        text_rank=int(r.text_rank),
    ) for r in (results[i] for i in range(n))]


class HybridSearcher(_Closeable):
    """Hybrid searcher combining vector and text search."""

    _searcher: CData
    _closed: bool

    def __init__(self, db: Database, bm25: BM25Index | None = None, config: HybridConfig | None = None) -> None:
        """Without ``bm25`` the text side is the index of :meth:`Database.enable_text_search`."""
        self._db = db
        self._searcher = lib.gv_hybrid_create(db._db, bm25._index if bm25 else ffi.NULL, _hybrid_config(config))
        if self._searcher == ffi.NULL:
            raise RuntimeError("Failed to create hybrid searcher")
        _depend(self, "db", db)
        _depend(self, "bm25", bm25)
        self._closed = False

    def close(self) -> None:
        if not self._closed and self._searcher != ffi.NULL:
            lib.gv_hybrid_destroy(self._searcher)
            self._searcher = ffi.NULL
            self._closed = True

    def search(self, query_vector: Sequence[float] | None, query_text: str | None, k: int) -> list[HybridResult]:
        vec_buf = _float_rows([query_vector], self._db.dimension) if query_vector else ffi.NULL
        text_buf = query_text.encode() if query_text else ffi.NULL
        results = ffi.new("GV_HybridResult[]", k)
        n = lib.gv_hybrid_search(self._searcher, vec_buf, text_buf, k, results)
        if n < 0:
            raise RuntimeError("Hybrid search failed")
        return _hybrid_results(results, n)

    def search_with_stats(self, query_vector: Sequence[float] | None, query_text: str | None, k: int) -> tuple[list[HybridResult], HybridStats]:
        vec_buf = _float_rows([query_vector], self._db.dimension) if query_vector else ffi.NULL
        text_buf = query_text.encode() if query_text else ffi.NULL
        results = ffi.new("GV_HybridResult[]", k)
        stats = ffi.new("GV_HybridStats *")
        n = lib.gv_hybrid_search_with_stats(self._searcher, vec_buf, text_buf, k, results, stats)
        if n < 0:
            raise RuntimeError("Hybrid search failed")
        result_list = _hybrid_results(results, n)
        stats_obj = HybridStats(
            vector_candidates=stats.vector_candidates,
            text_candidates=stats.text_candidates,
            unique_candidates=stats.unique_candidates,
            vector_search_time_ms=stats.vector_search_time_ms,
            text_search_time_ms=stats.text_search_time_ms,
            fusion_time_ms=stats.fusion_time_ms,
            total_time_ms=stats.total_time_ms,
        )
        return (result_list, stats_obj)

    def search_vector_only(self, query_vector: Sequence[float], k: int) -> list[HybridResult]:
        vec_buf = _float_rows([query_vector], self._db.dimension)
        results = ffi.new("GV_HybridResult[]", k)
        n = lib.gv_hybrid_search_vector_only(self._searcher, vec_buf, k, results)
        if n < 0:
            raise RuntimeError("Hybrid vector search failed")
        return _hybrid_results(results, n)

    def search_text_only(self, query_text: str, k: int) -> list[HybridResult]:
        results = ffi.new("GV_HybridResult[]", k)
        n = lib.gv_hybrid_search_text_only(self._searcher, query_text.encode(), k, results)
        if n < 0:
            raise RuntimeError("Hybrid text search failed")
        return _hybrid_results(results, n)

    def set_weights(self, vector_weight: float, text_weight: float) -> None:
        if lib.gv_hybrid_set_weights(self._searcher, vector_weight, text_weight) != 0:
            raise RuntimeError("Failed to set weights")


class AuthType(IntEnum):
    NONE = 0
    API_KEY = 1
    JWT = 2


class AuthScope(IntEnum):
    READ_WRITE = 0
    READ_ONLY = 1
    ADMIN = 2


class AuthResult(IntEnum):
    SUCCESS = 0
    INVALID_KEY = 1
    EXPIRED = 2
    INVALID_SIGNATURE = 3
    INVALID_FORMAT = 4
    MISSING = 5


@dataclass(frozen=True)
class APIKey:
    key_id: str
    key_hash: str
    description: str
    created_at: int
    expires_at: int
    enabled: bool


@dataclass(frozen=True)
class Identity:
    subject: str
    key_id: str | None
    auth_time: int
    expires_at: int


@dataclass
class JWTConfig:
    secret: str
    issuer: str | None = None
    audience: str | None = None
    clock_skew_seconds: int = 60


@dataclass
class AuthConfig:
    auth_type: AuthType = AuthType.NONE
    jwt_config: JWTConfig | None = None


class AuthManager(_Closeable):
    """Authentication manager for API key and JWT authentication."""

    _auth: CData
    _closed: bool

    def __init__(self, config: AuthConfig | None = None) -> None:
        c_config = ffi.new("GV_AuthConfig *")
        lib.gv_auth_config_init(c_config)
        self._jwt_secret = None
        self._jwt_issuer = None
        self._jwt_audience = None
        if config:
            c_config.type = int(config.auth_type)
            if config.jwt_config:
                self._jwt_secret = ffi.new("char[]", config.jwt_config.secret.encode())
                c_config.jwt.secret = self._jwt_secret
                c_config.jwt.secret_len = len(config.jwt_config.secret)
                if config.jwt_config.issuer:
                    self._jwt_issuer = ffi.new("char[]", config.jwt_config.issuer.encode())
                    c_config.jwt.issuer = self._jwt_issuer
                else:
                    c_config.jwt.issuer = ffi.NULL
                if config.jwt_config.audience:
                    self._jwt_audience = ffi.new("char[]", config.jwt_config.audience.encode())
                    c_config.jwt.audience = self._jwt_audience
                else:
                    c_config.jwt.audience = ffi.NULL
                c_config.jwt.clock_skew_seconds = config.jwt_config.clock_skew_seconds
        self._auth = lib.gv_auth_create(c_config)
        if self._auth == ffi.NULL:
            raise RuntimeError("Failed to create auth manager")
        self._closed = False

    def close(self) -> None:
        if not self._closed and self._auth != ffi.NULL:
            _close_dependents(self)
            lib.gv_auth_destroy(self._auth)
            self._auth = ffi.NULL
            self._closed = True

    def generate_api_key(self, description: str, expires_at: int = 0,
                         scope: "AuthScope | None" = None) -> tuple[str, str]:
        key_out = ffi.new("char[65]")
        key_id_out = ffi.new("char[33]")
        if scope is None:
            rc = lib.gv_auth_generate_api_key(self._auth, description.encode(), expires_at, key_out, key_id_out)
        else:
            rc = lib.gv_auth_generate_api_key_scoped(self._auth, description.encode(), expires_at,
                                                     int(scope), key_out, key_id_out)
        if rc != 0:
            raise RuntimeError("Failed to generate API key")
        return (ffi.string(key_out).decode("utf-8"), ffi.string(key_id_out).decode("utf-8"))

    def add_api_key(self, key_id: str, key_hash: str, description: str, expires_at: int = 0) -> None:
        if lib.gv_auth_add_api_key(self._auth, key_id.encode(), key_hash.encode(), description.encode(), expires_at) != 0:
            raise RuntimeError("Failed to add API key")

    def revoke_api_key(self, key_id: str) -> None:
        if lib.gv_auth_revoke_api_key(self._auth, key_id.encode()) != 0:
            raise RuntimeError("Failed to revoke API key")

    def list_api_keys(self) -> list[APIKey]:
        keys_ptr = ffi.new("GV_APIKey **")
        count_ptr = ffi.new("size_t *")
        if lib.gv_auth_list_api_keys(self._auth, keys_ptr, count_ptr) != 0:
            raise RuntimeError("Failed to list API keys")
        result = []
        for i in range(count_ptr[0]):
            k = keys_ptr[0][i]
            result.append(APIKey(
                key_id=_str(k.key_id),
                key_hash=_str(k.key_hash),
                description=_str(k.description),
                created_at=k.created_at,
                expires_at=k.expires_at,
                enabled=bool(k.enabled),
            ))
        lib.gv_auth_free_api_keys(keys_ptr[0], count_ptr[0])
        return result

    def _identify(self, check: Callable, credential: str) -> tuple[AuthResult, Identity | None]:
        identity = ffi.new("GV_Identity *")
        result = check(self._auth, credential.encode(), identity)
        if result != 0:
            return (AuthResult(result), None)
        out = Identity(
            subject=_str(identity.subject),
            key_id=_str(identity.key_id, None),
            auth_time=identity.auth_time,
            expires_at=identity.expires_at,
        )
        lib.gv_auth_free_identity(identity)
        return (AuthResult.SUCCESS, out)

    def verify_api_key(self, api_key: str) -> tuple[AuthResult, Identity | None]:
        return self._identify(lib.gv_auth_verify_api_key, api_key)

    def verify_jwt(self, token: str) -> tuple[AuthResult, Identity | None]:
        return self._identify(lib.gv_auth_verify_jwt, token)

    def authenticate(self, credential: str) -> tuple[AuthResult, Identity | None]:
        return self._identify(lib.gv_auth_authenticate, credential)

    def generate_jwt(self, subject: str, expires_in: int) -> str:
        token_out = ffi.new("char[2048]")
        if lib.gv_auth_generate_jwt(self._auth, subject.encode(), expires_in, token_out, 2048) != 0:
            raise RuntimeError("Failed to generate JWT")
        return ffi.string(token_out).decode("utf-8")

    @staticmethod
    def result_string(result: AuthResult) -> str:
        s = lib.gv_auth_result_string(int(result))
        if s == ffi.NULL:
            return "Unknown"
        return ffi.string(s).decode("utf-8")


class DocAggregation(IntEnum):
    MAX_SIM = 0
    AVG_SIM = 1
    SUM_SIM = 2


@dataclass
class MultiVecConfig:
    max_chunks_per_doc: int = 64
    aggregation: DocAggregation = DocAggregation.MAX_SIM


@dataclass(frozen=True)
class DocSearchResult:
    doc_id: int
    score: float
    num_chunks: int
    best_chunk_index: int


class MultiVecIndex(_AutoClose):
    def __init__(self, dimension: int, config: MultiVecConfig | None = None):
        cfg = ffi.new("GV_MultiVecConfig *")
        if config:
            cfg.max_chunks_per_doc = config.max_chunks_per_doc
            cfg.aggregation = int(config.aggregation)
        else:
            cfg.max_chunks_per_doc = 64
            cfg.aggregation = 0
        self._index = lib.gv_multivec_create(dimension, cfg)
        if self._index == ffi.NULL:
            raise RuntimeError("Failed to create multi-vector index")
        self._dimension = dimension

    def close(self) -> None:
        if self._index != ffi.NULL:
            lib.gv_multivec_destroy(self._index)
            self._index = ffi.NULL

    def add_document(self, doc_id: int, chunks: list[list[float]]) -> None:
        arr = _float_rows(chunks, self._dimension)
        if lib.gv_multivec_add_document(self._index, doc_id, arr, len(chunks), self._dimension) != 0:
            raise RuntimeError("Failed to add document")

    def delete_document(self, doc_id: int) -> None:
        if lib.gv_multivec_delete_document(self._index, doc_id) != 0:
            raise RuntimeError("Failed to delete document")

    def search(self, query: list[float], k: int = 10, distance: DistanceType = DistanceType.EUCLIDEAN) -> list[DocSearchResult]:
        results = ffi.new("GV_DocSearchResult[]", k)
        found = lib.gv_multivec_search(self._index, _float_rows([query], self._dimension), k, results, int(distance))
        return [DocSearchResult(doc_id=results[i].doc_id, score=results[i].score,
                                num_chunks=results[i].num_chunks, best_chunk_index=results[i].best_chunk_index)
                for i in range(max(0, found))]

    @property
    def document_count(self) -> int:
        return lib.gv_multivec_count_documents(self._index)

    @property
    def chunk_count(self) -> int:
        return lib.gv_multivec_count_chunks(self._index)


@dataclass(frozen=True)
class SnapshotInfo:
    snapshot_id: int
    timestamp_us: int
    vector_count: int
    label: str


class SnapshotManager(_AutoClose):
    def __init__(self, max_snapshots: int = 64):
        self._mgr = lib.gv_snapshot_manager_create(max_snapshots)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create snapshot manager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_snapshot_manager_destroy(self._mgr)
            self._mgr = ffi.NULL

    def create_snapshot(self, vectors: list[list[float]], dimension: int, label: str = "") -> int:
        arr = _float_rows(vectors, dimension) if len(vectors) else ffi.NULL
        sid = lib.gv_snapshot_create(self._mgr, len(vectors), arr, dimension, label.encode())
        if sid == 0:
            raise RuntimeError("Failed to create snapshot")
        return sid

    def list_snapshots(self, max_count: int = 64) -> list[SnapshotInfo]:
        infos = ffi.new("GV_SnapshotInfo[]", max_count)
        n = lib.gv_snapshot_list(self._mgr, infos, max_count)
        return [SnapshotInfo(snapshot_id=infos[i].snapshot_id, timestamp_us=infos[i].timestamp_us,
                             vector_count=infos[i].vector_count,
                             label=ffi.string(infos[i].label).decode("utf-8"))
                for i in range(max(0, n))]

    def open_snapshot(self, snapshot_id: int) -> list[list[float]]:
        """Open a snapshot and return its vectors."""
        snap = lib.gv_snapshot_open(self._mgr, snapshot_id)
        if snap == ffi.NULL:
            raise RuntimeError("Failed to open snapshot")
        try:
            count = lib.gv_snapshot_count(snap)
            dim = lib.gv_snapshot_dimension(snap)
            vectors = []
            for i in range(count):
                ptr = lib.gv_snapshot_get_vector(snap, i)
                if ptr != ffi.NULL:
                    vectors.append([ptr[j] for j in range(dim)])
            return vectors
        finally:
            lib.gv_snapshot_close(snap)

    def delete_snapshot(self, snapshot_id: int) -> None:
        if lib.gv_snapshot_delete(self._mgr, snapshot_id) != 0:
            raise RuntimeError("Failed to delete snapshot")


class TxnStatus(IntEnum):
    ACTIVE = 0
    COMMITTED = 1
    ABORTED = 2


class DBTransaction:
    """Database-level MVCC transaction (snapshot isolation) from ``Database.begin()``.

    Reads see a consistent snapshot as of begin; writes are staged and applied
    atomically at commit (write-write conflicts raise ``TransactionConflict``).
    Usable as a context manager - commits on clean exit, rolls back on exception.
    """
    def __init__(self, db, handle):
        self._db = db
        self._txn = handle
        self._done = False
        _depend(self, "db", db)

    def close(self) -> None:
        """Drop the staged writes; a later commit fails."""
        handle, self._txn = self._txn, ffi.NULL
        lib.gv_db_rollback(handle)

    def add_vector(self, vector: Sequence[float]) -> None:
        buf = ffi.new("float[]", [float(x) for x in vector])
        if lib.gv_db_txn_add_vector(self._txn, buf, len(vector)) != 0:
            raise RuntimeError("txn add_vector failed")

    def delete(self, vector_index: int) -> None:
        if lib.gv_db_txn_delete(self._txn, vector_index) != 0:
            raise RuntimeError("txn delete failed")

    def search(self, query: Sequence[float], k: int,
               distance: DistanceType = DistanceType.EUCLIDEAN) -> list[SearchHit]:
        qbuf = _float_rows([query], self._db.dimension)
        results = ffi.new("GV_SearchResult[]", k)
        n = lib.gv_db_txn_search(self._txn, qbuf, k, results, int(distance))
        if n < 0:
            raise RuntimeError("txn search failed")
        out: list[SearchHit] = []
        for i in range(n):
            res = results[i]
            vec = _copy_vector(res.vector) if res.vector != ffi.NULL else None
            out.append(SearchHit(distance=float(res.distance), vector=vec, id=int(res.id)))
        lib.gv_search_results_free(results, n)
        return out

    def commit(self) -> None:
        """Apply the transaction. Raises ``TransactionConflict`` on a write-write conflict."""
        if self._done:
            return
        handle, self._txn = self._txn, ffi.NULL
        rc = lib.gv_db_commit(handle)
        self._done = True
        if rc == 1:
            raise TransactionConflict("transaction aborted: write-write conflict")
        if rc != 0:
            raise RuntimeError("commit failed")

    def rollback(self) -> None:
        if not self._done:
            self.close()
            self._done = True

    def __enter__(self) -> "DBTransaction":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.rollback()
        else:
            self.commit()


class TransactionConflict(RuntimeError):
    """Raised when a transaction commit is rejected due to a write-write conflict."""


class Transaction:
    def __init__(self, txn, dimension: int, manager: "MVCCManager | None" = None):
        self._txn = txn
        self._dimension = dimension
        self._id = lib.gv_txn_id(txn)
        self._status = TxnStatus.ACTIVE
        _depend(self, "manager", manager)

    def close(self) -> None:
        """Roll back unless the transaction has ended."""
        if self._status == TxnStatus.ACTIVE:
            self.rollback()

    @property
    def id(self) -> int:
        return self._id

    @property
    def status(self) -> TxnStatus:
        return self._status

    def add_vector(self, data: list[float]) -> int:
        arr = _float_rows([data], self._dimension)
        result = lib.gv_txn_add_vector(self._txn, arr, len(data))
        if result < 0:
            raise RuntimeError("Failed to add vector in transaction")
        return result

    def delete_vector(self, index: int) -> None:
        if lib.gv_txn_delete_vector(self._txn, index) != 0:
            raise RuntimeError("Failed to delete vector in transaction")

    def get_vector(self, index: int, dimension: int) -> list[float]:
        if dimension != self._dimension:
            raise ValueError(f"vectors hold {self._dimension} dimensions, not {dimension}")
        out = ffi.new("float[]", dimension)
        if lib.gv_txn_get_vector(self._txn, index, out) != 0:
            raise RuntimeError("Vector not visible in this transaction")
        return [out[i] for i in range(dimension)]

    @property
    def count(self) -> int:
        return lib.gv_txn_count(self._txn)

    def commit(self) -> None:
        if lib.gv_txn_commit(self._txn) != 0:
            raise RuntimeError("Transaction commit failed")
        self._txn, self._status = ffi.NULL, TxnStatus.COMMITTED

    def rollback(self) -> None:
        if lib.gv_txn_rollback(self._txn) != 0:
            raise RuntimeError("Transaction rollback failed")
        self._txn, self._status = ffi.NULL, TxnStatus.ABORTED

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.status == TxnStatus.ACTIVE:
            if exc_type:
                self.rollback()
            else:
                self.commit()
        return False


class MVCCManager(_AutoClose):
    def __init__(self, dimension: int):
        self._mgr = lib.gv_mvcc_create(dimension)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create MVCC manager")
        self._dimension = dimension

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            _close_dependents(self)
            lib.gv_mvcc_destroy(self._mgr)
            self._mgr = ffi.NULL

    def begin(self) -> Transaction:
        txn = lib.gv_txn_begin(self._mgr)
        if txn == ffi.NULL:
            raise RuntimeError("Failed to begin transaction")
        return Transaction(txn, self._dimension, self)

    def gc(self) -> int:
        return lib.gv_mvcc_gc(self._mgr)

    @property
    def version_count(self) -> int:
        return lib.gv_mvcc_version_count(self._mgr)

    @property
    def active_txn_count(self) -> int:
        return lib.gv_mvcc_active_txn_count(self._mgr)


class PlanStrategy(IntEnum):
    EXACT_SCAN = 0
    INDEX_SEARCH = 1
    OVERSAMPLE_FILTER = 2


@dataclass(frozen=True)
class QueryPlan:
    strategy: PlanStrategy
    ef_search: int
    nprobe: int
    rerank_top: int
    estimated_cost: float
    estimated_recall: float
    use_metadata_index: bool
    oversample_k: int
    explanation: str


@dataclass
class CollectionStats:
    total_vectors: int = 0
    dimension: int = 0
    index_type: int = 0
    deleted_ratio: float = 0.0
    avg_vectors_per_filter_match: float = 0.0
    last_search_latency_us: int = 0


class QueryOptimizer(_AutoClose):
    def __init__(self):
        self._opt = lib.gv_optimizer_create()
        if self._opt == ffi.NULL:
            raise RuntimeError("Failed to create query optimizer")

    def close(self) -> None:
        if self._opt != ffi.NULL:
            lib.gv_optimizer_destroy(self._opt)
            self._opt = ffi.NULL

    def update_stats(self, stats: CollectionStats) -> None:
        cs = ffi.new("GV_CollectionStats *")
        cs.total_vectors = stats.total_vectors
        cs.dimension = stats.dimension
        cs.index_type = stats.index_type
        cs.deleted_ratio = stats.deleted_ratio
        cs.avg_vectors_per_filter_match = stats.avg_vectors_per_filter_match
        cs.last_search_latency_us = stats.last_search_latency_us
        lib.gv_optimizer_update_stats(self._opt, cs)

    def plan(self, k: int, has_filter: bool = False, filter_selectivity: float = 1.0) -> QueryPlan:
        plan = ffi.new("GV_QueryPlan *")
        lib.gv_optimizer_plan(self._opt, k, int(has_filter), filter_selectivity, plan)
        return QueryPlan(
            strategy=PlanStrategy(plan.strategy),
            ef_search=plan.ef_search, nprobe=plan.nprobe,
            rerank_top=plan.rerank_top, estimated_cost=plan.estimated_cost,
            estimated_recall=plan.estimated_recall,
            use_metadata_index=bool(plan.use_metadata_index),
            oversample_k=plan.oversample_k,
            explanation=ffi.string(plan.explanation).decode("utf-8"),
        )

    def recommend_ef_search(self, k: int) -> int:
        return lib.gv_optimizer_recommend_ef_search(self._opt, k)

    def recommend_nprobe(self, k: int) -> int:
        return lib.gv_optimizer_recommend_nprobe(self._opt, k)


class FieldType(IntEnum):
    INT = 0
    FLOAT = 1
    STRING = 2
    BOOL = 3


class PayloadOp(IntEnum):
    EQ = 0
    NE = 1
    GT = 2
    GE = 3
    LT = 4
    LE = 5
    CONTAINS = 6
    PREFIX = 7


class PayloadIndex(_AutoClose):
    def __init__(self):
        self._idx = lib.gv_payload_index_create()
        if self._idx == ffi.NULL:
            raise RuntimeError("Failed to create payload index")

    def close(self) -> None:
        if self._idx != ffi.NULL:
            lib.gv_payload_index_destroy(self._idx)
            self._idx = ffi.NULL

    def add_field(self, name: str, field_type: FieldType) -> None:
        if lib.gv_payload_index_add_field(self._idx, name.encode(), int(field_type)) != 0:
            raise RuntimeError(f"Failed to add field: {name}")

    def insert_int(self, vector_id: int, field: str, value: int) -> None:
        lib.gv_payload_index_insert_int(self._idx, vector_id, field.encode(), value)

    def insert_float(self, vector_id: int, field: str, value: float) -> None:
        lib.gv_payload_index_insert_float(self._idx, vector_id, field.encode(), value)

    def insert_string(self, vector_id: int, field: str, value: str) -> None:
        lib.gv_payload_index_insert_string(self._idx, vector_id, field.encode(), value.encode())

    def insert_bool(self, vector_id: int, field: str, value: bool) -> None:
        lib.gv_payload_index_insert_bool(self._idx, vector_id, field.encode(), int(value))

    def remove(self, vector_id: int) -> None:
        lib.gv_payload_index_remove(self._idx, vector_id)

    @property
    def field_count(self) -> int:
        return lib.gv_payload_index_field_count(self._idx)

    @property
    def total_entries(self) -> int:
        return lib.gv_payload_index_total_entries(self._idx)


@dataclass
class DedupConfig:
    epsilon: float = 0.001
    num_hash_tables: int = 4
    hash_bits: int = 16
    seed: int = 42


@dataclass(frozen=True)
class DedupResult:
    original_index: int
    duplicate_index: int
    distance: float


class DedupIndex(_AutoClose):
    def __init__(self, dimension: int, config: DedupConfig | None = None):
        cfg = ffi.new("GV_DedupConfig *")
        c = config or DedupConfig()
        cfg.epsilon = c.epsilon
        cfg.num_hash_tables = c.num_hash_tables
        cfg.hash_bits = c.hash_bits
        cfg.seed = c.seed
        self._dedup = lib.gv_dedup_create(dimension, cfg)
        if self._dedup == ffi.NULL:
            raise RuntimeError("Failed to create dedup index")

    def close(self) -> None:
        if self._dedup != ffi.NULL:
            lib.gv_dedup_destroy(self._dedup)
            self._dedup = ffi.NULL

    def check(self, data: list[float]) -> bool:
        arr = ffi.new("float[]", data)
        return lib.gv_dedup_check(self._dedup, arr, len(data)) >= 0

    def insert(self, data: list[float]) -> bool:
        arr = ffi.new("float[]", data)
        return lib.gv_dedup_insert(self._dedup, arr, len(data)) == 0

    def scan(self, max_results: int = 1000) -> list[DedupResult]:
        results = ffi.new("GV_DedupResult[]", max_results)
        n = lib.gv_dedup_scan(self._dedup, results, max_results)
        return [DedupResult(original_index=results[i].original_index,
                            duplicate_index=results[i].duplicate_index,
                            distance=results[i].distance)
                for i in range(max(0, n))]

    @property
    def count(self) -> int:
        return lib.gv_dedup_count(self._dedup)

    def clear(self) -> None:
        lib.gv_dedup_clear(self._dedup)


class MigrationStatus(IntEnum):
    PENDING = 0
    RUNNING = 1
    COMPLETED = 2
    FAILED = 3
    CANCELLED = 4


@dataclass(frozen=True)
class MigrationInfo:
    status: MigrationStatus
    progress: float
    vectors_migrated: int
    total_vectors: int
    elapsed_us: int
    error_message: str


class Migration(_AutoClose):
    def __init__(self, source_data: list[list[float]], dimension: int,
                 new_index_type: IndexType, config=None):
        self._mig = ffi.NULL
        self._source = _float_rows(source_data, dimension) if len(source_data) else ffi.NULL
        cfg_ptr = ffi.NULL
        self._mig = lib.gv_migration_start(self._source, len(source_data), dimension,
                                             int(new_index_type), cfg_ptr)
        if self._mig == ffi.NULL:
            raise RuntimeError("Failed to start migration")

    def get_info(self) -> MigrationInfo:
        info = ffi.new("GV_MigrationInfo *")
        lib.gv_migration_get_info(self._mig, info)
        return MigrationInfo(
            status=MigrationStatus(info.status), progress=info.progress,
            vectors_migrated=info.vectors_migrated, total_vectors=info.total_vectors,
            elapsed_us=info.elapsed_us,
            error_message=ffi.string(info.error_message).decode("utf-8"),
        )

    def wait(self) -> None:
        if lib.gv_migration_wait(self._mig) != 0:
            raise RuntimeError("Migration wait failed")

    def cancel(self) -> None:
        lib.gv_migration_cancel(self._mig)

    def close(self) -> None:
        if self._mig != ffi.NULL:
            lib.gv_migration_destroy(self._mig)
            self._mig = ffi.NULL


@dataclass(frozen=True)
class VersionInfo:
    version_id: int
    timestamp_us: int
    vector_count: int
    dimension: int
    label: str
    data_size_bytes: int


class VersionManager(_AutoClose):
    def __init__(self, max_versions: int = 64):
        self._mgr = lib.gv_version_manager_create(max_versions)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create version manager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_version_manager_destroy(self._mgr)
            self._mgr = ffi.NULL

    def create_version(self, vectors: list[list[float]], dimension: int, label: str = "") -> int:
        arr = _float_rows(vectors, dimension) if len(vectors) else ffi.NULL
        vid = lib.gv_version_create(self._mgr, arr, len(vectors), dimension, label.encode())
        if vid == 0:
            raise RuntimeError("Failed to create version")
        return vid

    def list_versions(self, max_count: int = 64) -> list[VersionInfo]:
        infos = ffi.new("GV_VersionInfo[]", max_count)
        n = lib.gv_version_list(self._mgr, infos, max_count)
        return [VersionInfo(version_id=infos[i].version_id, timestamp_us=infos[i].timestamp_us,
                            vector_count=infos[i].vector_count, dimension=infos[i].dimension,
                            label=ffi.string(infos[i].label).decode("utf-8"),
                            data_size_bytes=infos[i].data_size_bytes)
                for i in range(max(0, n))]

    @property
    def count(self) -> int:
        return lib.gv_version_count(self._mgr)

    def delete_version(self, version_id: int) -> None:
        if lib.gv_version_delete(self._mgr, version_id) != 0:
            raise RuntimeError("Failed to delete version")


class ReadPolicy(IntEnum):
    LEADER_ONLY = 0
    ROUND_ROBIN = 1
    LEAST_LAG = 2
    RANDOM = 3


class BloomFilter(_AutoClose):
    def __init__(self, expected_items: int = 1000, fp_rate: float = 0.01):
        self._bf = lib.gv_bloom_create(expected_items, fp_rate)
        if self._bf == ffi.NULL:
            raise RuntimeError("Failed to create Bloom filter")

    def close(self) -> None:
        if self._bf != ffi.NULL:
            lib.gv_bloom_destroy(self._bf)
            self._bf = ffi.NULL

    def add(self, data: bytes) -> None:
        lib.gv_bloom_add(self._bf, data, len(data))

    def add_string(self, s: str) -> None:
        lib.gv_bloom_add_string(self._bf, s.encode())

    def check(self, data: bytes) -> bool:
        return lib.gv_bloom_check(self._bf, data, len(data)) == 1

    def check_string(self, s: str) -> bool:
        return lib.gv_bloom_check_string(self._bf, s.encode()) == 1

    def __contains__(self, item) -> bool:
        if isinstance(item, str):
            return self.check_string(item)
        return self.check(item)

    @property
    def count(self) -> int:
        return lib.gv_bloom_count(self._bf)

    @property
    def false_positive_rate(self) -> float:
        return lib.gv_bloom_fp_rate(self._bf)

    def clear(self) -> None:
        lib.gv_bloom_clear(self._bf)


@dataclass(frozen=True)
class TraceSpan:
    name: str
    start_us: int
    duration_us: int
    metadata: str | None


class QueryTrace(_AutoClose):
    def __init__(self):
        self._trace = lib.gv_trace_begin()
        if self._trace == ffi.NULL:
            raise RuntimeError("Failed to begin trace")

    def end(self) -> None:
        lib.gv_trace_end(self._trace)

    def close(self) -> None:
        if self._trace != ffi.NULL:
            lib.gv_trace_destroy(self._trace)
            self._trace = ffi.NULL

    def span_start(self, name: str) -> None:
        lib.gv_trace_span_start(self._trace, name.encode())

    def span_end(self) -> None:
        lib.gv_trace_span_end(self._trace)

    def to_json(self) -> str:
        s = lib.gv_trace_to_json(self._trace)
        if s == ffi.NULL:
            return "{}"
        result = ffi.string(s).decode("utf-8")
        lib.gv_free(s)
        return result

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end()
        self.close()
        return False


class CachePolicy(IntEnum):
    LRU = 0
    LFU = 1


@dataclass
class CacheConfig:
    max_entries: int = 1024
    max_memory_bytes: int = 64 * 1024 * 1024
    ttl_seconds: int = 60
    invalidate_after_mutations: int = 0
    policy: CachePolicy = CachePolicy.LRU


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    evictions: int
    invalidations: int
    current_entries: int
    current_memory: int
    hit_rate: float


class Cache(_AutoClose):
    def __init__(self, config: CacheConfig | None = None):
        cfg = ffi.new("GV_CacheConfig *")
        lib.gv_cache_config_init(cfg)
        if config:
            cfg.max_entries = config.max_entries
            cfg.max_memory_bytes = config.max_memory_bytes
            cfg.ttl_seconds = config.ttl_seconds
            cfg.invalidate_after_mutations = config.invalidate_after_mutations
            cfg.policy = int(config.policy)
        self._cache = lib.gv_cache_create(cfg)
        if self._cache == ffi.NULL:
            raise RuntimeError("Failed to create cache")

    def close(self) -> None:
        if self._cache != ffi.NULL:
            lib.gv_cache_destroy(self._cache)
            self._cache = ffi.NULL

    def generation(self) -> int:
        """Generation to pass to store(); capture it before running the search."""
        return int(lib.gv_cache_generation(self._cache))

    def lookup(self, query: Sequence[float], k: int,
               distance: DistanceType = DistanceType.EUCLIDEAN
               ) -> Optional[tuple[list[int], list[float]]]:
        """Return the cached (indices, distances) for this query, or None on a miss."""
        qbuf = _as_float_buffer(query)
        result = ffi.new("GV_CachedResult *")
        rc = lib.gv_cache_lookup(self._cache, qbuf, len(qbuf), k, int(distance), result)
        if rc < 0:
            raise RuntimeError("cache lookup failed")
        if rc == 0:
            return None
        try:
            return ([int(result.indices[i]) for i in range(result.count)],
                    [float(result.distances[i]) for i in range(result.count)])
        finally:
            lib.gv_cache_free_result(result)

    def store(self, query: Sequence[float], k: int, indices: Sequence[int],
              distances: Sequence[float], generation: int,
              distance: DistanceType = DistanceType.EUCLIDEAN) -> bool:
        """Cache a result computed at `generation`; returns False if it went stale meanwhile."""
        if len(indices) != len(distances):
            raise ValueError("indices and distances must have the same length")
        qbuf = _as_float_buffer(query)
        ibuf = ffi.new("size_t[]", list(indices) or [0])
        dbuf = ffi.new("float[]", list(distances) or [0.0])
        rc = lib.gv_cache_store(self._cache, generation, qbuf, len(qbuf), k, int(distance),
                                ibuf, dbuf, len(indices))
        if rc < 0:
            raise RuntimeError("cache store failed")
        return rc == 0

    def notify_mutation(self) -> None:
        lib.gv_cache_notify_mutation(self._cache)

    def invalidate_all(self) -> None:
        lib.gv_cache_invalidate_all(self._cache)

    def get_stats(self) -> CacheStats:
        stats = ffi.new("GV_CacheStats *")
        lib.gv_cache_get_stats(self._cache, stats)
        return CacheStats(hits=stats.hits, misses=stats.misses,
                          evictions=stats.evictions, invalidations=stats.invalidations,
                          current_entries=stats.current_entries,
                          current_memory=stats.current_memory, hit_rate=stats.hit_rate)

    def reset_stats(self) -> None:
        lib.gv_cache_reset_stats(self._cache)


class SchemaFieldType(IntEnum):
    STRING = 0
    INT = 1
    FLOAT = 2
    BOOL = 3


@dataclass(frozen=True)
class SchemaField:
    name: str
    type: SchemaFieldType
    required: bool
    default_value: str


@dataclass(frozen=True)
class SchemaDiff:
    name: str
    added: bool
    removed: bool
    type_changed: bool
    old_type: SchemaFieldType | None
    new_type: SchemaFieldType | None


class Schema(_AutoClose):
    def __init__(self, version: int = 1):
        self._schema = lib.gv_schema_create(version)
        if self._schema == ffi.NULL:
            raise RuntimeError("Failed to create schema")

    def close(self) -> None:
        if self._schema != ffi.NULL:
            lib.gv_schema_destroy(self._schema)
            self._schema = ffi.NULL

    def add_field(self, name: str, field_type: SchemaFieldType,
                  required: bool = False, default_value: str = "") -> None:
        if lib.gv_schema_add_field(self._schema, name.encode(), int(field_type),
                                    int(required), default_value.encode()) != 0:
            raise RuntimeError(f"Failed to add field: {name}")

    def remove_field(self, name: str) -> None:
        if lib.gv_schema_remove_field(self._schema, name.encode()) != 0:
            raise RuntimeError(f"Failed to remove field: {name}")

    def has_field(self, name: str) -> bool:
        return lib.gv_schema_has_field(self._schema, name.encode()) == 1

    @property
    def field_count(self) -> int:
        return lib.gv_schema_field_count(self._schema)

    def validate(self, metadata: dict[str, str]) -> bool:
        n = len(metadata)
        c_keys = ffi.new("char *[]", n)
        c_values = ffi.new("char *[]", n)
        _keepalive = []
        for i, (k, v) in enumerate(metadata.items()):
            ck = ffi.new("char[]", k.encode())
            cv = ffi.new("char[]", v.encode())
            c_keys[i] = ck
            c_values[i] = cv
            _keepalive.extend([ck, cv])
        return lib.gv_schema_validate(self._schema, c_keys, c_values, n) == 0

    def to_json(self) -> str:
        s = lib.gv_schema_to_json(self._schema)
        if s == ffi.NULL:
            return "{}"
        result = ffi.string(s).decode("utf-8")
        lib.gv_free(s)
        return result

    def is_compatible(self, other: "Schema") -> bool:
        return lib.gv_schema_is_compatible(self._schema, other._schema) == 0


class Codebook(_AutoClose):
    def __init__(self, dimension: int = 0, m: int = 0, nbits: int = 8, *, _ptr=None):
        if _ptr:
            self._cb = _ptr
        else:
            self._cb = lib.gv_codebook_create(dimension, m, nbits)
            if self._cb == ffi.NULL:
                raise RuntimeError("Failed to create codebook")

    def close(self) -> None:
        if self._cb != ffi.NULL:
            lib.gv_codebook_destroy(self._cb)
            self._cb = ffi.NULL

    def train(self, data: list[list[float]], train_iters: int = 25) -> None:
        arr = _float_rows(data, self._cb.dimension)
        if lib.gv_codebook_train(self._cb, arr, len(data), train_iters) != 0:
            raise RuntimeError("Codebook training failed")

    def encode(self, vector: list[float]) -> bytes:
        arr = _float_rows([vector], self._cb.dimension)
        m = self._cb.m
        codes = ffi.new("uint8_t[]", m)
        if lib.gv_codebook_encode(self._cb, arr, codes) != 0:
            raise RuntimeError("Encoding failed")
        return bytes(codes[i] for i in range(m))

    def decode(self, codes: bytes) -> list[float]:
        if len(codes) != self._cb.m:
            raise ValueError(f"expected {self._cb.m} codes, got {len(codes)}")
        c_codes = ffi.new("uint8_t[]", list(codes))
        dim = self._cb.dimension
        output = ffi.new("float[]", dim)
        if lib.gv_codebook_decode(self._cb, c_codes, output) != 0:
            raise RuntimeError("Decoding failed")
        return [output[i] for i in range(dim)]

    def save(self, filepath: str) -> None:
        if lib.gv_codebook_save(self._cb, filepath.encode()) != 0:
            raise RuntimeError("Failed to save codebook")

    @classmethod
    def load(cls, filepath: str) -> "Codebook":
        cb = lib.gv_codebook_load(filepath.encode())
        if cb == ffi.NULL:
            raise RuntimeError("Failed to load codebook")
        return cls(_ptr=cb)

    def copy(self) -> "Codebook":
        cb = lib.gv_codebook_copy(self._cb)
        if cb == ffi.NULL:
            raise RuntimeError("Failed to copy codebook")
        return Codebook(_ptr=cb)


class PointIDMap(_AutoClose):
    def __init__(self, initial_capacity: int = 1024):
        self._map = lib.gv_point_id_create(initial_capacity)
        if self._map == ffi.NULL:
            raise MemoryError("Failed to create PointIDMap")

    def close(self) -> None:
        if self._map != ffi.NULL:
            lib.gv_point_id_destroy(self._map)
            self._map = ffi.NULL

    def set(self, string_id: str, index: int) -> None:
        if lib.gv_point_id_set(self._map, string_id.encode(), index) != 0:
            raise RuntimeError(f"Failed to set point ID: {string_id}")

    def get(self, string_id: str) -> int:
        out = ffi.new("size_t *")
        if lib.gv_point_id_get(self._map, string_id.encode(), out) != 0:
            raise KeyError(string_id)
        return out[0]

    def remove(self, string_id: str) -> None:
        lib.gv_point_id_remove(self._map, string_id.encode())

    def __contains__(self, string_id: str) -> bool:
        return lib.gv_point_id_has(self._map, string_id.encode()) == 1

    def __len__(self) -> int:
        return lib.gv_point_id_count(self._map)

    def reverse_lookup(self, index: int) -> Optional[str]:
        for size in (256, 1 << 16, 1 << 24):
            buf = ffi.new("char[]", size)
            if lib.gv_point_id_reverse_lookup_copy(self._map, index, buf, size) == 0:
                return ffi.string(buf).decode()
        return None

    @staticmethod
    def generate_uuid() -> str:
        buf = ffi.new("char[64]")
        lib.gv_point_id_generate_uuid(buf, 64)
        return ffi.string(buf).decode()

    def save(self, filepath: str) -> None:
        if lib.gv_point_id_save(self._map, filepath.encode()) != 0:
            raise RuntimeError("Failed to save PointIDMap")

    @classmethod
    def load(cls, filepath: str) -> "PointIDMap":
        m = lib.gv_point_id_load(filepath.encode())
        if m == ffi.NULL:
            raise RuntimeError("Failed to load PointIDMap")
        obj = cls.__new__(cls)
        obj._map = m
        return obj


class TLSVersion(IntEnum):
    TLS_1_2 = 0
    TLS_1_3 = 1


@dataclass
class TLSConfig:
    cert_file: str = ""
    key_file: str = ""
    ca_file: str = ""
    min_version: TLSVersion = TLSVersion.TLS_1_2
    cipher_list: str = ""
    verify_client: bool = False


class TLSContext(_AutoClose):
    def __init__(self, config: TLSConfig):
        _ka: list = []
        c_cfg = ffi.new("GV_TLSConfig *")
        lib.gv_tls_config_init(c_cfg)
        c_cfg.cert_file = _cstr(config.cert_file, _ka) if config.cert_file else ffi.NULL
        c_cfg.key_file = _cstr(config.key_file, _ka) if config.key_file else ffi.NULL
        c_cfg.min_version = config.min_version.value
        c_cfg.verify_client = 1 if config.verify_client else 0
        self._ctx = lib.gv_tls_create(c_cfg)

    def close(self) -> None:
        if self._ctx != ffi.NULL:
            lib.gv_tls_destroy(self._ctx)
            self._ctx = ffi.NULL

    @staticmethod
    def is_available() -> bool:
        return lib.gv_tls_is_available() == 1

    def cert_days_remaining(self) -> int:
        return lib.gv_tls_cert_days_remaining(self._ctx)


@dataclass(frozen=True)
class ThresholdResult:
    index: int
    distance: float


def search_with_threshold(db: 'Database', query: list[float], k: int,
                           distance_type: int, threshold: float) -> list[ThresholdResult]:
    c_query = _float_rows([query], db.dimension)
    c_results = ffi.new("GV_ThresholdResult[]", k)
    count = lib.gv_db_search_with_threshold(db._db, c_query, k, distance_type, threshold, c_results)
    if count < 0:
        raise RuntimeError("Threshold search failed")
    return [ThresholdResult(index=c_results[i].index, distance=c_results[i].distance) for i in range(count)]


@dataclass
class VectorFieldConfig:
    name: str
    dimension: int
    distance_type: int = 0


@dataclass(frozen=True)
class NamedVectorHit:
    """A point found by one of its vectors; a smaller distance is closer."""

    point_id: int
    distance: float


class NamedVectorStore(_Closeable):
    """Points that each hold several vectors, one per named field, searched exactly field by field.

    Point ids are small integers: memory grows with the largest id in use.
    """

    def __init__(self) -> None:
        self._store = lib.gv_named_vectors_create()
        if self._store == ffi.NULL:
            raise MemoryError("Failed to create NamedVectorStore")

    def close(self) -> None:
        if self._store != ffi.NULL:
            lib.gv_named_vectors_destroy(self._store)
            self._store = ffi.NULL

    def __del__(self) -> None:
        if hasattr(self, "_store"):
            self.close()

    def add_field(self, name: str, dimension: int, distance_type: int = DistanceType.EUCLIDEAN) -> None:
        """Add a field; points already stored have no vector in it."""
        keep: list[Any] = []
        config = ffi.new("GV_VectorFieldConfig *", {
            "name": _cstr(name, keep), "dimension": dimension, "distance_type": int(distance_type)})
        if lib.gv_named_vectors_add_field(self._store, config) != 0:
            raise GigaVectorError(f"Failed to add field: {name}")

    def remove_field(self, name: str) -> None:
        """Drop a field and its vectors."""
        if lib.gv_named_vectors_remove_field(self._store, name.encode()) != 0:
            raise KeyError(name)

    def field(self, name: str) -> VectorFieldConfig:
        """Configuration of a field."""
        config = ffi.new("GV_VectorFieldConfig *")
        if lib.gv_named_vectors_get_field(self._store, name.encode(), config) != 0:
            raise KeyError(name)
        return VectorFieldConfig(name, config.dimension, config.distance_type)

    def _write(self, call: Callable, point_id: int, vectors: Mapping[str, Sequence[float]], problem: str) -> None:
        if not vectors:
            raise ValueError("a point needs at least one vector")
        keep: list[Any] = []
        rows = ffi.new("GV_NamedVector[]", len(vectors))
        for row, (name, vector) in zip(rows, vectors.items()):
            want = self.field(name).dimension
            if len(vector) != want:
                raise ValueError(f"field {name!r} holds {want} dimensions, not {len(vector)}")
            data = _as_float_buffer(vector)
            keep.append(data)
            row.field_name, row.data, row.dimension = _cstr(name, keep), data, want
        if call(self._store, point_id, rows, len(vectors)) != 0:
            raise GigaVectorError(f"{problem}: {point_id}")

    def insert(self, point_id: int, vectors: Mapping[str, Sequence[float]]) -> None:
        """Add a point with a vector for each named field given."""
        self._write(lib.gv_named_vectors_insert, point_id, vectors, "the point exists already or memory ran out")

    def update(self, point_id: int, vectors: Mapping[str, Sequence[float]]) -> None:
        """Replace the vectors given; the point keeps its others."""
        self._write(lib.gv_named_vectors_update, point_id, vectors, "there is no such point")

    def delete(self, point_id: int) -> bool:
        """Delete a point; False when there is none."""
        return lib.gv_named_vectors_delete(self._store, point_id) == 0

    def get(self, point_id: int, field: str) -> Optional[list[float]]:
        """A point's vector in ``field``, or None."""
        dimension = self.field(field).dimension
        out = ffi.new("float[]", dimension)
        if lib.gv_named_vectors_get_copy(self._store, point_id, field.encode(), out, dimension) < 0:
            return None
        return ffi.unpack(out, dimension)

    def search(self, field: str, query: Sequence[float], k: int = 10) -> list[NamedVectorHit]:
        """The ``k`` points whose vector in ``field`` is closest to ``query``."""
        want = self.field(field).dimension
        if len(query) != want:
            raise ValueError(f"field {field!r} holds {want} dimensions, not {len(query)}")
        if k <= 0:
            raise ValueError("k must be positive")
        k = min(k, max(1, self.count()))
        hits = ffi.new("GV_NamedSearchResult[]", k)
        n = lib.gv_named_vectors_search(self._store, field.encode(), _as_float_buffer(query), k, hits)
        if n < 0:
            raise GigaVectorError("named vector search failed")
        return [NamedVectorHit(hits[i].point_index, hits[i].distance) for i in range(n)]

    def save(self, path: str) -> None:
        if lib.gv_named_vectors_save(self._store, path.encode()) != 0:
            raise GigaVectorError(f"Failed to save named vectors to {path}")

    @classmethod
    def load(cls, path: str) -> "NamedVectorStore":
        store = lib.gv_named_vectors_load(path.encode())
        if store == ffi.NULL:
            raise GigaVectorError(f"Failed to load named vectors from {path}")
        self = cls.__new__(cls)
        self._store = store
        return self

    def field_count(self) -> int:
        return lib.gv_named_vectors_field_count(self._store)

    def count(self) -> int:
        return lib.gv_named_vectors_count(self._store)


def delete_by_filter(db: 'Database', filter_expr: str) -> int:
    result = lib.gv_db_delete_by_filter(db._db, _filter_text(filter_expr))
    if result < 0:
        raise RuntimeError("Delete by filter failed")
    return result


def update_metadata_by_filter(db: 'Database', filter_expr: str,
                               keys: list[str], values: list[str]) -> int:
    c_keys = [ffi.new("char[]", k.encode()) for k in keys]
    c_vals = [ffi.new("char[]", v.encode()) for v in values]
    c_keys_arr = ffi.new("char *[]", c_keys)
    c_vals_arr = ffi.new("char *[]", c_vals)
    result = lib.gv_db_update_metadata_by_filter(db._db, _filter_text(filter_expr),
                                                  c_keys_arr, c_vals_arr, len(keys))
    if result < 0:
        raise RuntimeError("Update metadata by filter failed")
    return result


def count_by_filter(db: 'Database', filter_expr: str) -> int:
    result = lib.gv_db_count_by_filter(db._db, _filter_text(filter_expr))
    if result < 0:
        raise RuntimeError("Count by filter failed")
    return result


@dataclass
class GrpcConfig:
    port: int = 50051
    bind_address: str = "0.0.0.0"
    max_connections: int = 100
    max_message_bytes: int = 16 * 1024 * 1024
    thread_pool_size: int = 4
    enable_compression: bool = False
    auth_token: Optional[str] = None
    allow_unauthenticated: bool = False
    max_requests_per_second: float = 0.0
    request_timeout_ms: int = 0
    tls_cert_file: Optional[str] = None
    tls_key_file: Optional[str] = None
    rbac_namespace: Optional[str] = None


@dataclass(frozen=True)
class GrpcStats:
    total_requests: int
    active_connections: int
    bytes_sent: int
    bytes_received: int
    errors: int
    avg_latency_us: float


class RemoteShardClient:
    """gRPC-style client for remote shard search."""

    def __init__(
        self,
        host: str,
        port: int,
        dimension: int,
        distance: DistanceType = DistanceType.EUCLIDEAN,
        *,
        timeout_ms: int = 5000,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.dimension = int(dimension)
        self.distance = distance
        self.timeout_ms = int(timeout_ms)

    def search(
        self,
        query_embedding: Sequence[float],
        k: int,
        distance: Optional[DistanceType] = None,
    ) -> list[tuple[int, float]]:
        if len(query_embedding) != self.dimension:
            raise ValueError(
                f"query dimension {len(query_embedding)} != shard dimension {self.dimension}",
            )
        c_query = ffi.new("float[]", list(query_embedding))
        resp = ffi.new("GV_GrpcSearchResponse *")
        rc = lib.gv_grpc_client_search(
            self.host.encode(),
            self.port,
            c_query,
            self.dimension,
            k,
            int(distance if distance is not None else self.distance),
            resp,
            self.timeout_ms,
        )
        if rc < 0:
            raise RuntimeError(f"remote shard search failed for {self.host}:{self.port}")
        try:
            return [
                (int(resp.indices[i]), float(resp.distances[i]))
                for i in range(resp.count)
            ]
        finally:
            lib.gv_grpc_search_response_free(resp)

    def train_ivfdisk(self, data: Sequence[Sequence[float]]) -> None:
        """Train IVFDisk centroids on a remote IVFDisk shard via GV_MSG_IVFDISK_TRAIN."""
        if not data:
            raise ValueError("train data must be non-empty")
        dim = len(data[0])
        if dim != self.dimension:
            raise ValueError(
                f"train dimension {dim} != shard dimension {self.dimension}",
            )
        flat: list[float] = []
        for row in data:
            if len(row) != dim:
                raise ValueError("all train rows must have the same dimension")
            flat.extend(float(x) for x in row)
        count = len(data)
        c_data = ffi.new("float[]", flat)
        rc = lib.gv_grpc_client_ivfdisk_train(
            self.host.encode(),
            self.port,
            c_data,
            count,
            self.dimension,
            self.timeout_ms,
        )
        if rc != 0:
            raise RuntimeError(
                f"remote IVFDisk train failed for {self.host}:{self.port}",
            )


class GrpcServer(_AutoClose):
    def __init__(self, db: "Database | CData", config: Optional[GrpcConfig] = None):
        self._db = db
        db_ptr = db._db if isinstance(db, Database) else db
        c_cfg = ffi.new("GV_GrpcConfig *")
        lib.gv_grpc_config_init(c_cfg)
        self._bind_address = None
        self._keepalive = []
        if config:
            c_cfg.port = config.port
            c_cfg.max_connections = config.max_connections
            c_cfg.max_message_bytes = config.max_message_bytes
            c_cfg.thread_pool_size = config.thread_pool_size
            c_cfg.enable_compression = 1 if config.enable_compression else 0
            self._bind_address = ffi.new("char[]", config.bind_address.encode())
            c_cfg.bind_address = self._bind_address
            c_cfg.allow_unauthenticated = 1 if config.allow_unauthenticated else 0
            if config.max_requests_per_second:
                c_cfg.max_requests_per_second = config.max_requests_per_second
            if config.request_timeout_ms:
                c_cfg.request_timeout_ms = config.request_timeout_ms
            for field in ("auth_token", "tls_cert_file", "tls_key_file", "rbac_namespace"):
                value = getattr(config, field)
                if value is not None:
                    buf = ffi.new("char[]", value.encode())
                    self._keepalive.append(buf)
                    setattr(c_cfg, field, buf)
        self._server = lib.gv_grpc_create(db_ptr, c_cfg)
        if self._server == ffi.NULL:
            raise RuntimeError("Failed to create gRPC server")
        if isinstance(db, Database):
            _depend(self, "db", db)

    def start(self) -> None:
        if lib.gv_grpc_start(self._server) != 0:
            raise RuntimeError("Failed to start gRPC server")

    def stop(self) -> None:
        lib.gv_grpc_stop(self._server)

    def close(self) -> None:
        if self._server != ffi.NULL:
            lib.gv_grpc_destroy(self._server)
            self._server = ffi.NULL

    def is_running(self) -> bool:
        return lib.gv_grpc_is_running(self._server) == 1

    def get_stats(self) -> GrpcStats:
        s = ffi.new("GV_GrpcStats *")
        lib.gv_grpc_get_stats(self._server, s)
        return GrpcStats(total_requests=s.total_requests, active_connections=s.active_connections,
                         bytes_sent=s.bytes_sent, bytes_received=s.bytes_received,
                         errors=s.errors, avg_latency_us=s.avg_latency_us)


class AutoEmbedProvider(IntEnum):
    OPENAI = 0
    GOOGLE = 1
    HUGGINGFACE = 2
    CUSTOM = 3


_AUTO_EMBED_DEFAULTS: dict[AutoEmbedProvider, tuple[str, int]] = {
    AutoEmbedProvider.OPENAI: ("text-embedding-3-small", 1536),
    AutoEmbedProvider.GOOGLE: ("text-embedding-004", 768),
    AutoEmbedProvider.HUGGINGFACE: ("sentence-transformers/all-MiniLM-L6-v2", 384),
    AutoEmbedProvider.CUSTOM: ("text-embedding-3-small", 1536),
}


def _auto_embed_model_and_dimension(
    provider: AutoEmbedProvider, model_name: str, dimension: int
) -> tuple[str, int]:
    default_model, default_dim = _AUTO_EMBED_DEFAULTS[provider]
    if provider == AutoEmbedProvider.GOOGLE:
        if model_name == "text-embedding-3-small":
            model_name = default_model
        if dimension == 1536:
            dimension = default_dim
    elif model_name == "":
        model_name = default_model
    if dimension <= 0:
        dimension = default_dim
    return model_name, dimension


@dataclass
class AutoEmbedConfig:
    provider: AutoEmbedProvider = AutoEmbedProvider.OPENAI
    api_key: str = ""
    model_name: str = "text-embedding-3-small"
    base_url: str = ""
    dimension: int = 1536
    cache_embeddings: bool = True
    max_cache_entries: int = 10000
    max_text_length: int = 8192
    batch_size: int = 32


@dataclass(frozen=True)
class AutoEmbedStats:
    total_embeddings: int
    cache_hits: int
    cache_misses: int
    api_calls: int
    api_errors: int
    avg_latency_ms: float


class AutoEmbedder(_AutoClose):
    def __init__(self, config: AutoEmbedConfig):
        c_cfg = ffi.new("GV_AutoEmbedConfig *")
        lib.gv_auto_embed_config_init(c_cfg)
        c_cfg.provider = config.provider.value
        model_name, dimension = _auto_embed_model_and_dimension(
            config.provider, config.model_name, config.dimension
        )
        _refs: list = []
        self._api_key = ffi.new("char[]", config.api_key.encode())
        self._model = ffi.new("char[]", model_name.encode())
        c_cfg.api_key = self._api_key
        c_cfg.model_name = self._model
        c_cfg.dimension = dimension
        if config.base_url:
            c_cfg.base_url = _cstr(config.base_url, _refs)
        c_cfg.cache_embeddings = 1 if config.cache_embeddings else 0
        c_cfg.max_cache_entries = config.max_cache_entries
        c_cfg.batch_size = config.batch_size
        self._embedder = lib.gv_auto_embed_create(c_cfg)
        if self._embedder == ffi.NULL:
            raise RuntimeError(
                "Failed to create AutoEmbedder. "
                "This feature requires libcurl - recompile the library with libcurl-dev installed."
            )

    def close(self) -> None:
        if self._embedder != ffi.NULL:
            lib.gv_auto_embed_destroy(self._embedder)
            self._embedder = ffi.NULL

    def embed_text(self, text: str) -> list[float]:
        out_dim = ffi.new("size_t *")
        result = lib.gv_auto_embed_text(self._embedder, text.encode(), out_dim)
        if result == ffi.NULL:
            raise RuntimeError("Failed to embed text")
        dim = out_dim[0]
        vec = [result[i] for i in range(dim)]
        lib.gv_free(result)
        return vec

    def get_stats(self) -> AutoEmbedStats:
        s = ffi.new("GV_AutoEmbedStats *")
        lib.gv_auto_embed_get_stats(self._embedder, s)
        return AutoEmbedStats(total_embeddings=s.total_embeddings, cache_hits=s.cache_hits,
                              cache_misses=s.cache_misses, api_calls=s.api_calls,
                              api_errors=s.api_errors, avg_latency_ms=s.avg_latency_ms)


@dataclass
class DiskANNConfig:
    max_degree: int = 64
    alpha: float = 1.2
    build_beam_width: int = 128
    search_beam_width: int = 64
    data_path: str = ""
    cache_size_mb: int = 256


@dataclass(frozen=True)
class DiskANNStats:
    total_vectors: int
    graph_edges: int
    cache_hits: int
    cache_misses: int
    disk_reads: int
    avg_search_latency_us: float
    memory_usage_bytes: int
    disk_usage_bytes: int


class DiskANNIndex(_AutoClose):
    def __init__(self, dimension: int, config: Optional[DiskANNConfig] = None):
        c_cfg = ffi.new("GV_DiskANNConfig *")
        lib.gv_diskann_config_init(c_cfg)
        if config:
            c_cfg.max_degree = config.max_degree
            c_cfg.alpha = config.alpha
            c_cfg.build_beam_width = config.build_beam_width
            c_cfg.search_beam_width = config.search_beam_width
            if config.data_path:
                self._data_path = ffi.new("char[]", config.data_path.encode())
                c_cfg.data_path = self._data_path
            c_cfg.cache_size_mb = config.cache_size_mb
        self._index = lib.gv_diskann_create(dimension, c_cfg)
        if self._index == ffi.NULL:
            raise MemoryError("Failed to create DiskANN index")
        self._dim = dimension

    def close(self) -> None:
        if self._index != ffi.NULL:
            lib.gv_diskann_destroy(self._index)
            self._index = ffi.NULL

    def build(self, data: list[list[float]]) -> None:
        c_data = _float_rows(data, self._dim)
        if lib.gv_diskann_build(self._index, c_data, len(data), self._dim) != 0:
            raise RuntimeError("DiskANN build failed")

    def insert(self, vector: list[float]) -> None:
        c_data = ffi.new("float[]", vector)
        if lib.gv_diskann_insert(self._index, c_data, len(vector)) != 0:
            raise RuntimeError("DiskANN insert failed")

    def search(self, query: list[float], k: int = 10) -> list[tuple[int, float]]:
        c_query = ffi.new("float[]", query)
        c_results = ffi.new("GV_DiskANNResult[]", k)
        count = lib.gv_diskann_search(self._index, c_query, len(query), k, c_results)
        if count < 0:
            raise RuntimeError("DiskANN search failed")
        return [(c_results[i].index, c_results[i].distance) for i in range(count)]

    def count(self) -> int:
        return lib.gv_diskann_count(self._index)

    def get_stats(self) -> DiskANNStats:
        s = ffi.new("GV_DiskANNStats *")
        lib.gv_diskann_get_stats(self._index, s)
        return DiskANNStats(total_vectors=s.total_vectors, graph_edges=s.graph_edges,
                            cache_hits=s.cache_hits, cache_misses=s.cache_misses,
                            disk_reads=s.disk_reads, avg_search_latency_us=s.avg_search_latency_us,
                            memory_usage_bytes=s.memory_usage_bytes, disk_usage_bytes=s.disk_usage_bytes)


@dataclass(frozen=True)
class GroupHit:
    index: int
    distance: float


@dataclass(frozen=True)
class SearchGroup:
    group_value: str
    hits: list[GroupHit]


@dataclass
class GroupSearchConfig:
    group_by: str = ""
    group_limit: int = 10
    hits_per_group: int = 3
    distance_type: int = 0
    oversample: int = 0


class GroupedSearch:
    @staticmethod
    def search(db_ptr: CData, query: list[float], config: GroupSearchConfig) -> list[SearchGroup]:
        c_cfg = ffi.new("GV_GroupSearchConfig *")
        lib.gv_group_search_config_init(c_cfg)
        keep: list = []
        c_cfg.group_by = _cstr(config.group_by, keep)
        c_cfg.group_limit = config.group_limit
        c_cfg.hits_per_group = config.hits_per_group
        c_cfg.distance_type = config.distance_type
        if config.oversample > 0:
            c_cfg.oversample = config.oversample

        c_query = _float_rows([query], lib.gv_database_dimension(db_ptr))
        c_result = ffi.new("GV_GroupedResult *")
        ret = lib.gv_group_search(db_ptr, c_query, len(query), c_cfg, c_result)
        if ret != 0:
            raise RuntimeError("Grouped search failed")

        groups = []
        for i in range(c_result.group_count):
            g = c_result.groups[i]
            group_val = _str(g.group_value)
            hits = [GroupHit(index=g.hits[j].index, distance=g.hits[j].distance)
                    for j in range(g.hit_count)]
            groups.append(SearchGroup(group_value=group_val, hits=hits))

        lib.gv_group_search_free_result(c_result)
        return groups


@dataclass(frozen=True)
class GeoPoint:
    lat: float
    lng: float


@dataclass(frozen=True)
class GeoResult:
    point_index: int
    lat: float
    lng: float
    distance_km: float


class GeoIndex(_AutoClose):
    def __init__(self):
        self._index = lib.gv_geo_create()
        if self._index == ffi.NULL:
            raise MemoryError("Failed to create GeoIndex")

    def close(self) -> None:
        if self._index != ffi.NULL:
            lib.gv_geo_destroy(self._index)
            self._index = ffi.NULL

    def insert(self, point_index: int, lat: float, lng: float) -> None:
        if lib.gv_geo_insert(self._index, point_index, lat, lng) != 0:
            raise RuntimeError("Geo insert failed")

    def radius_search(self, lat: float, lng: float, radius_km: float, max_results: int = 100) -> list[GeoResult]:
        c_results = ffi.new("GV_GeoResult[]", max_results)
        count = lib.gv_geo_radius_search(self._index, lat, lng, radius_km, c_results, max_results)
        if count < 0:
            raise RuntimeError("Geo radius search failed")
        return [GeoResult(point_index=c_results[i].point_index, lat=c_results[i].lat,
                          lng=c_results[i].lng, distance_km=c_results[i].distance_km)
                for i in range(count)]

    def count(self) -> int:
        return lib.gv_geo_count(self._index)

    @staticmethod
    def distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        return lib.gv_geo_distance_km(lat1, lng1, lat2, lng2)


@dataclass
class LateInteractionConfig:
    token_dimension: int = 128
    max_doc_tokens: int = 512
    max_query_tokens: int = 32
    candidate_pool: int = 1000


@dataclass(frozen=True)
class LateInteractionResult:
    doc_index: int
    score: float


class LateInteractionIndex(_AutoClose):
    def __init__(self, config: Optional[LateInteractionConfig] = None):
        c_cfg = ffi.new("GV_LateInteractionConfig *")
        lib.gv_late_interaction_config_init(c_cfg)
        if config:
            c_cfg.token_dimension = config.token_dimension
            c_cfg.max_doc_tokens = config.max_doc_tokens
            c_cfg.max_query_tokens = config.max_query_tokens
            c_cfg.candidate_pool = config.candidate_pool
        self._index = lib.gv_late_interaction_create(c_cfg)
        if self._index == ffi.NULL:
            raise MemoryError("Failed to create LateInteractionIndex")
        self._token_dimension = c_cfg.token_dimension or LateInteractionConfig.token_dimension

    def close(self) -> None:
        if self._index != ffi.NULL:
            lib.gv_late_interaction_destroy(self._index)
            self._index = ffi.NULL

    def add_doc(self, token_embeddings: list[list[float]]) -> None:
        c_data = _float_rows(token_embeddings, self._token_dimension)
        if lib.gv_late_interaction_add_doc(self._index, c_data, len(token_embeddings)) != 0:
            raise RuntimeError("Failed to add document")

    def search(self, query_tokens: list[list[float]], k: int = 10) -> list[LateInteractionResult]:
        c_query = _float_rows(query_tokens, self._token_dimension)
        c_results = ffi.new("GV_LateInteractionResult[]", k)
        count = lib.gv_late_interaction_search(self._index, c_query, len(query_tokens), k, c_results)
        if count < 0:
            raise RuntimeError("Late interaction search failed")
        return [LateInteractionResult(doc_index=c_results[i].doc_index, score=c_results[i].score)
                for i in range(count)]

    def count(self) -> int:
        return lib.gv_late_interaction_count(self._index)


@dataclass
class RecommendConfig:
    positive_weight: float = 1.0
    negative_weight: float = 0.5
    distance_type: int = 1
    oversample: int = 2
    exclude_input: bool = True


@dataclass(frozen=True)
class RecommendResult:
    index: int
    score: float


class Recommender:
    @staticmethod
    def recommend_by_id(db_ptr: CData, positive_ids: list[int], negative_ids: list[int] = None,
                         k: int = 10, config: Optional[RecommendConfig] = None) -> list[RecommendResult]:
        c_cfg = ffi.new("GV_RecommendConfig *")
        lib.gv_recommend_config_init(c_cfg)
        if config:
            c_cfg.positive_weight = config.positive_weight
            c_cfg.negative_weight = config.negative_weight
            c_cfg.distance_type = config.distance_type
            c_cfg.oversample = config.oversample
            c_cfg.exclude_input = 1 if config.exclude_input else 0

        c_pos = ffi.new("size_t[]", positive_ids)
        neg_ids = negative_ids or []
        c_neg = ffi.new("size_t[]", neg_ids) if neg_ids else ffi.NULL
        c_results = ffi.new("GV_RecommendResult[]", k)

        count = lib.gv_recommend_by_id(db_ptr, c_pos, len(positive_ids),
                                        c_neg, len(neg_ids), k, c_cfg, c_results)
        if count < 0:
            raise RuntimeError("Recommendation failed")
        return [RecommendResult(index=c_results[i].index, score=c_results[i].score)
                for i in range(count)]


@dataclass(frozen=True)
class AliasInfo:
    alias_name: str
    collection_name: str
    created_at: int
    updated_at: int


class AliasManager(_AutoClose):
    def __init__(self):
        self._mgr = lib.gv_alias_manager_create()
        if self._mgr == ffi.NULL:
            raise MemoryError("Failed to create AliasManager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_alias_manager_destroy(self._mgr)
            self._mgr = ffi.NULL

    def create(self, alias_name: str, collection_name: str) -> None:
        if lib.gv_alias_create(self._mgr, alias_name.encode(), collection_name.encode()) != 0:
            raise RuntimeError(f"Failed to create alias: {alias_name}")

    def update(self, alias_name: str, new_collection: str) -> None:
        if lib.gv_alias_update(self._mgr, alias_name.encode(), new_collection.encode()) != 0:
            raise RuntimeError(f"Failed to update alias: {alias_name}")

    def delete(self, alias_name: str) -> None:
        lib.gv_alias_delete(self._mgr, alias_name.encode())

    def resolve(self, alias_name: str) -> Optional[str]:
        result = lib.gv_alias_resolve(self._mgr, alias_name.encode())
        if result == ffi.NULL:
            return None
        return ffi.string(result).decode()

    def swap(self, alias_a: str, alias_b: str) -> None:
        if lib.gv_alias_swap(self._mgr, alias_a.encode(), alias_b.encode()) != 0:
            raise RuntimeError("Failed to swap aliases")

    def count(self) -> int:
        return lib.gv_alias_count(self._mgr)

    def exists(self, alias_name: str) -> bool:
        return lib.gv_alias_exists(self._mgr, alias_name.encode()) == 1


class VacuumState(IntEnum):
    IDLE = 0
    RUNNING = 1
    COMPLETED = 2
    FAILED = 3


@dataclass
class VacuumConfig:
    min_deleted_count: int = 100
    min_fragmentation_ratio: float = 0.1
    batch_size: int = 1000
    priority: int = 0
    interval_sec: int = 600


@dataclass(frozen=True)
class VacuumStats:
    state: int
    vectors_compacted: int
    bytes_reclaimed: int
    fragmentation_before: float
    fragmentation_after: float
    duration_ms: int
    total_runs: int


class VacuumManager(_AutoClose):
    def __init__(self, db: "Database | CData", config: Optional[VacuumConfig] = None):
        c_cfg = ffi.new("GV_VacuumConfig *")
        lib.gv_vacuum_config_init(c_cfg)
        if config:
            c_cfg.min_deleted_count = config.min_deleted_count
            c_cfg.min_fragmentation_ratio = config.min_fragmentation_ratio
            c_cfg.batch_size = config.batch_size
            c_cfg.priority = config.priority
            c_cfg.interval_sec = config.interval_sec
        self._mgr = lib.gv_vacuum_create(db._db if isinstance(db, Database) else db, c_cfg)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create VacuumManager")
        if isinstance(db, Database):
            _depend(self, "db", db)

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_vacuum_destroy(self._mgr)
            self._mgr = ffi.NULL

    def run(self) -> None:
        if lib.gv_vacuum_run(self._mgr) != 0:
            raise RuntimeError("Vacuum failed")

    def start_auto(self) -> None:
        lib.gv_vacuum_start_auto(self._mgr)

    def stop_auto(self) -> None:
        lib.gv_vacuum_stop_auto(self._mgr)

    def get_fragmentation(self) -> float:
        return lib.gv_vacuum_get_fragmentation(self._mgr)

    def get_stats(self) -> VacuumStats:
        s = ffi.new("GV_VacuumStats *")
        lib.gv_vacuum_get_stats(self._mgr, s)
        return VacuumStats(state=s.state, vectors_compacted=s.vectors_compacted,
                           bytes_reclaimed=s.bytes_reclaimed, fragmentation_before=s.fragmentation_before,
                           fragmentation_after=s.fragmentation_after, duration_ms=s.duration_ms,
                           total_runs=s.total_runs)


class ConsistencyLevel(IntEnum):
    STRONG = 0
    EVENTUAL = 1
    BOUNDED_STALENESS = 2
    SESSION = 3


class ConsistencyManager:
    """Decides whether a replica is fresh enough for a read.

    It reads nothing itself: ask :meth:`allows` with the replica's lag and position, and send the read to
    the leader when it says no. Positions are any growing number, such as a write-ahead log offset.
    """

    def __init__(self, default_level: ConsistencyLevel = ConsistencyLevel.STRONG):
        self._mgr = lib.gv_consistency_create(int(default_level))
        if self._mgr == ffi.NULL:
            raise MemoryError("Failed to create ConsistencyManager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_consistency_destroy(self._mgr)
            self._mgr = ffi.NULL

    def __del__(self) -> None:
        if hasattr(self, "_mgr"):
            self.close()

    def set_default(self, level: ConsistencyLevel) -> None:
        if lib.gv_consistency_set_default(self._mgr, int(level)) != 0:
            raise GigaVectorError("Failed to set the default consistency level")

    def get_default(self) -> ConsistencyLevel:
        return ConsistencyLevel(lib.gv_consistency_get_default(self._mgr))

    def new_session(self) -> int:
        """A token for reads that must see the session's own writes."""
        return lib.gv_consistency_new_session(self._mgr)

    def record_write(self, session: int, position: int) -> None:
        """Note that ``session`` wrote up to ``position``."""
        if lib.gv_consistency_update_session(self._mgr, session, position) != 0:
            raise KeyError(session)

    def session_position(self, session: int) -> int:
        """Last position ``session`` wrote, 0 when it wrote nothing or is unknown."""
        return lib.gv_consistency_get_session_position(self._mgr, session)

    def allows(self, *, lag_ms: int = 0, position: int = 0, level: Optional[ConsistencyLevel] = None,
               max_staleness_ms: int = 0, session: int = 0) -> bool:
        """Whether a replica ``lag_ms`` behind and caught up to ``position`` may serve the read.

        ``level`` defaults to :meth:`get_default`. STRONG always answers no, and so does SESSION for a token
        this manager does not know.
        """
        config = ffi.new("GV_ConsistencyConfig *", {
            "level": int(self.get_default() if level is None else level),
            "max_staleness_ms": max_staleness_ms, "session_token": session})
        answer = lib.gv_consistency_check(self._mgr, config, lag_ms, position)
        if answer < 0:
            raise GigaVectorError("consistency check failed")
        return answer == 1


@dataclass
class QuotaConfig:
    max_vectors: int = 0
    max_memory_bytes: int = 0
    max_qps: float = 0.0
    max_ips: float = 0.0
    max_storage_bytes: int = 0
    max_collections: int = 0


@dataclass(frozen=True)
class QuotaUsage:
    current_vectors: int
    current_memory_bytes: int
    current_qps: float
    current_ips: float
    total_throttled: int
    total_rejected: int


class QuotaResult(IntEnum):
    OK = 0
    THROTTLED = 1
    EXCEEDED = 2


class QuotaManager(_AutoClose):
    def __init__(self):
        self._mgr = lib.gv_quota_create()
        if self._mgr == ffi.NULL:
            raise MemoryError("Failed to create QuotaManager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            _close_dependents(self)
            lib.gv_quota_destroy(self._mgr)
            self._mgr = ffi.NULL

    def set_quota(self, tenant_id: str, config: QuotaConfig) -> None:
        c_cfg = ffi.new("GV_QuotaConfig *")
        lib.gv_quota_config_init(c_cfg)
        c_cfg.max_vectors = config.max_vectors
        c_cfg.max_memory_bytes = config.max_memory_bytes
        c_cfg.max_qps = config.max_qps
        c_cfg.max_ips = config.max_ips
        c_cfg.max_storage_bytes = config.max_storage_bytes
        c_cfg.max_collections = config.max_collections
        if lib.gv_quota_set(self._mgr, tenant_id.encode(), c_cfg) != 0:
            raise RuntimeError("Failed to set quota")

    def check_insert(self, tenant_id: str, count: int = 1) -> QuotaResult:
        return QuotaResult(lib.gv_quota_check_insert(self._mgr, tenant_id.encode(), count))

    def check_query(self, tenant_id: str) -> QuotaResult:
        return QuotaResult(lib.gv_quota_check_query(self._mgr, tenant_id.encode()))

    def get_usage(self, tenant_id: str) -> QuotaUsage:
        u = ffi.new("GV_QuotaUsage *")
        lib.gv_quota_get_usage(self._mgr, tenant_id.encode(), u)
        return QuotaUsage(current_vectors=u.current_vectors, current_memory_bytes=u.current_memory_bytes,
                          current_qps=u.current_qps, current_ips=u.current_ips,
                          total_throttled=u.total_throttled, total_rejected=u.total_rejected)


class CompressionType(IntEnum):
    NONE = 0
    LZ4 = 1
    ZSTD = 2
    SNAPPY = 3


@dataclass
class CompressionConfig:
    type: CompressionType = CompressionType.LZ4
    level: int = 1
    min_size: int = 64


@dataclass(frozen=True)
class CompressionStats:
    total_compressed: int
    total_decompressed: int
    bytes_in: int
    bytes_out: int
    avg_ratio: float


class Compressor(_AutoClose):
    def __init__(self, config: Optional[CompressionConfig] = None):
        c_cfg = ffi.new("GV_CompressionConfig *")
        lib.gv_compression_config_init(c_cfg)
        if config:
            c_cfg.type = config.type.value
            c_cfg.level = config.level
            c_cfg.min_size = config.min_size
        self._comp = lib.gv_compression_create(c_cfg)
        if self._comp == ffi.NULL:
            raise RuntimeError("Failed to create Compressor")

    def close(self) -> None:
        if self._comp != ffi.NULL:
            lib.gv_compression_destroy(self._comp)
            self._comp = ffi.NULL

    def compress(self, data: bytes) -> bytes:
        bound = lib.gv_compress_bound(self._comp, len(data))
        out_buf = ffi.new("char[]", bound)
        out_len = lib.gv_compress(self._comp, data, len(data), out_buf, bound)
        if out_len == 0:
            raise RuntimeError("Compression failed")
        return ffi.buffer(out_buf, out_len)[:]

    def decompress(self, data: bytes, max_output: int = 0) -> bytes:
        if max_output == 0:
            max_output = len(data) * 10
        out_buf = ffi.new("char[]", max_output)
        out_len = lib.gv_decompress(self._comp, data, len(data), out_buf, max_output)
        if out_len == 0:
            raise RuntimeError("Decompression failed")
        return ffi.buffer(out_buf, out_len)[:]

    def get_stats(self) -> CompressionStats:
        s = ffi.new("GV_CompressionStats *")
        lib.gv_compression_get_stats(self._comp, s)
        return CompressionStats(total_compressed=s.total_compressed, total_decompressed=s.total_decompressed,
                                bytes_in=s.bytes_in, bytes_out=s.bytes_out, avg_ratio=s.avg_ratio)


class EventType(IntEnum):
    INSERT = 1
    UPDATE = 2
    DELETE = 4
    ALL = 7


@dataclass
class WebhookConfig:
    url: str = ""
    event_mask: int = 7
    secret: str = ""
    max_retries: int = 3
    timeout_ms: int = 5000


@dataclass(frozen=True)
class WebhookStats:
    events_fired: int
    webhooks_delivered: int
    webhooks_failed: int
    callbacks_invoked: int


class WebhookManager(_AutoClose):
    def __init__(self):
        self._mgr = lib.gv_webhook_create()
        if self._mgr == ffi.NULL:
            raise MemoryError("Failed to create WebhookManager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_webhook_destroy(self._mgr)
            self._mgr = ffi.NULL

    def register(self, webhook_id: str, config: WebhookConfig) -> None:
        c_cfg = ffi.new("GV_WebhookConfig *")
        keep: list = []
        c_cfg.url = _cstr(config.url, keep)
        c_cfg.event_mask = config.event_mask
        c_cfg.secret = _cstr(config.secret or None, keep)
        c_cfg.max_retries = config.max_retries
        c_cfg.timeout_ms = config.timeout_ms
        c_cfg.active = 1
        if lib.gv_webhook_register(self._mgr, webhook_id.encode(), c_cfg) != 0:
            raise RuntimeError("Failed to register webhook")

    def unregister(self, webhook_id: str) -> None:
        lib.gv_webhook_unregister(self._mgr, webhook_id.encode())

    def pause(self, webhook_id: str) -> None:
        lib.gv_webhook_pause(self._mgr, webhook_id.encode())

    def resume(self, webhook_id: str) -> None:
        lib.gv_webhook_resume(self._mgr, webhook_id.encode())

    def get_stats(self) -> WebhookStats:
        s = ffi.new("GV_WebhookStats *")
        lib.gv_webhook_get_stats(self._mgr, s)
        return WebhookStats(events_fired=s.events_fired, webhooks_delivered=s.webhooks_delivered,
                            webhooks_failed=s.webhooks_failed, callbacks_invoked=s.callbacks_invoked)


class Permission(IntEnum):
    READ = 1
    WRITE = 2
    DELETE = 4
    ADMIN = 8
    ALL = 15


class RBACManager(_AutoClose):
    def __init__(self):
        self._mgr = lib.gv_rbac_create()
        if self._mgr == ffi.NULL:
            raise MemoryError("Failed to create RBACManager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            _close_dependents(self)
            lib.gv_rbac_destroy(self._mgr)
            self._mgr = ffi.NULL

    def create_role(self, name: str) -> None:
        if lib.gv_rbac_create_role(self._mgr, name.encode()) != 0:
            raise RuntimeError(f"Failed to create role: {name}")

    def delete_role(self, name: str) -> None:
        lib.gv_rbac_delete_role(self._mgr, name.encode())

    def add_rule(self, role_name: str, resource: str, permissions: int) -> None:
        if lib.gv_rbac_add_rule(self._mgr, role_name.encode(), resource.encode(), permissions) != 0:
            raise RuntimeError("Failed to add rule")

    def assign_role(self, user_id: str, role_name: str) -> None:
        if lib.gv_rbac_assign_role(self._mgr, user_id.encode(), role_name.encode()) != 0:
            raise RuntimeError("Failed to assign role")

    def revoke_role(self, user_id: str, role_name: str) -> None:
        lib.gv_rbac_revoke_role(self._mgr, user_id.encode(), role_name.encode())

    def check(self, user_id: str, resource: str, permission: Permission) -> bool:
        return lib.gv_rbac_check(self._mgr, user_id.encode(), resource.encode(), permission.value) == 1

    def init_defaults(self) -> None:
        if lib.gv_rbac_init_defaults(self._mgr) != 0:
            raise RuntimeError("Failed to initialize default roles")

    def save(self, filepath: str) -> None:
        if lib.gv_rbac_save(self._mgr, filepath.encode()) != 0:
            raise RuntimeError("Failed to save RBAC config")

    @classmethod
    def load(cls, filepath: str) -> "RBACManager":
        mgr = lib.gv_rbac_load(filepath.encode())
        if mgr == ffi.NULL:
            raise RuntimeError("Failed to load RBAC config")
        obj = cls.__new__(cls)
        obj._mgr = mgr
        return obj


@dataclass(frozen=True)
class MMRConfig:
    lambda_: float = 0.5
    distance_type: DistanceType = DistanceType.COSINE


@dataclass(frozen=True)
class MMRResult:
    index: int
    score: float
    relevance: float
    diversity: float


def mmr_rerank(
    query: Sequence[float],
    candidates: Sequence[Sequence[float]],
    candidate_indices: Sequence[int],
    candidate_distances: Sequence[float],
    k: int,
    config: Optional[MMRConfig] = None,
) -> list[MMRResult]:
    dim = len(query)
    n = len(candidate_indices)
    if len(candidates) != n or len(candidate_distances) != n:
        raise ValueError("candidates, candidate_indices and candidate_distances must have the same length")
    q = ffi.new("float[]", list(query))
    cands = _float_rows(candidates, dim)
    c_idx = ffi.new("size_t[]", list(candidate_indices))
    c_dist = ffi.new("float[]", list(candidate_distances))
    c_cfg = ffi.new("GV_MMRConfig *")
    lib.gv_mmr_config_init(c_cfg)
    if config:
        setattr(c_cfg, 'lambda', config.lambda_)
        c_cfg.distance_type = config.distance_type.value
    results = ffi.new("GV_MMRResult[]", k)
    rc = lib.gv_mmr_rerank(q, dim, cands, c_idx, c_dist, n, k, c_cfg, results)
    if rc < 0:
        raise RuntimeError("MMR rerank failed")
    return [MMRResult(results[i].index, results[i].score, results[i].relevance, results[i].diversity) for i in range(rc)]


@dataclass(frozen=True)
class RankSignal:
    name: str
    value: float


@dataclass(frozen=True)
class RankedResult:
    index: int
    final_score: float
    vector_score: float


class RankExpr(_AutoClose):
    def __init__(self, expression: str):
        self._expr = lib.gv_rank_expr_parse(expression.encode())
        if self._expr == ffi.NULL:
            raise ValueError(f"Failed to parse ranking expression: {expression}")

    @classmethod
    def weighted(cls, signal_weights: dict[str, float]) -> "RankExpr":
        names = list(signal_weights.keys())
        weights = list(signal_weights.values())
        c_names = [ffi.new("char[]", n.encode()) for n in names]
        c_names_arr = ffi.new("const char *[]", c_names)
        c_weights = ffi.new("double[]", weights)
        obj = cls.__new__(cls)
        obj._expr = lib.gv_rank_expr_create_weighted(len(names), c_names_arr, c_weights)
        if obj._expr == ffi.NULL:
            raise ValueError("Failed to create weighted expression")
        return obj

    def eval(self, vector_score: float, signals: Sequence[RankSignal]) -> float:
        c_sigs = ffi.new("GV_RankSignal[]", len(signals))
        keepalive = []
        for i, s in enumerate(signals):
            buf = ffi.new("char[]", s.name.encode())
            keepalive.append(buf)
            c_sigs[i].name = buf
            c_sigs[i].value = s.value
        return lib.gv_rank_expr_eval(self._expr, vector_score, c_sigs, len(signals))

    def close(self) -> None:
        if self._expr != ffi.NULL:
            lib.gv_rank_expr_destroy(self._expr)
            self._expr = ffi.NULL


class QuantType(IntEnum):
    BINARY = 0
    TERNARY = 1
    TWO_BIT = 2
    FOUR_BIT = 3
    EIGHT_BIT = 4


class QuantMode(IntEnum):
    SYMMETRIC = 0
    ASYMMETRIC = 1


@dataclass(frozen=True)
class QuantConfig:
    type: QuantType = QuantType.FOUR_BIT
    mode: QuantMode = QuantMode.SYMMETRIC
    use_rabitq: bool = False
    rabitq_seed: int = 42


class QuantCodebook(_AutoClose):
    def __init__(self, _ptr: CData):
        self._cb = _ptr

    @classmethod
    def train(cls, vectors: Sequence[Sequence[float]], config: Optional[QuantConfig] = None) -> "QuantCodebook":
        count = len(vectors)
        dim = len(vectors[0])
        c_vecs = _float_rows(vectors, dim)
        c_cfg = ffi.new("GV_QuantConfig *")
        lib.gv_quant_config_init(c_cfg)
        if config:
            c_cfg.type = config.type.value
            c_cfg.mode = config.mode.value
            c_cfg.use_rabitq = 1 if config.use_rabitq else 0
            c_cfg.rabitq_seed = config.rabitq_seed
        cb = lib.gv_quant_train(c_vecs, count, dim, c_cfg)
        if cb == ffi.NULL:
            raise RuntimeError("Failed to train quantization codebook")
        return cls(cb)

    def encode(self, vector: Sequence[float]) -> bytes:
        dim = len(vector)
        c_vec = ffi.new("float[]", list(vector))
        code_sz = lib.gv_quant_code_size(self._cb, dim)
        codes = ffi.new("uint8_t[]", code_sz)
        if lib.gv_quant_encode(self._cb, c_vec, dim, codes) != 0:
            raise RuntimeError("Quantization encode failed")
        return bytes(ffi.buffer(codes, code_sz))

    def distance(self, query: Sequence[float], codes: bytes) -> float:
        dim = len(query)
        code_sz = lib.gv_quant_code_size(self._cb, dim)
        if len(codes) != code_sz:
            raise ValueError(f"expected {code_sz} code bytes for dim {dim}, got {len(codes)}")
        c_q = ffi.new("float[]", list(query))
        c_codes = ffi.new("uint8_t[]", codes)
        return lib.gv_quant_distance(self._cb, c_q, dim, c_codes)

    def memory_ratio(self, dimension: int) -> float:
        return lib.gv_quant_memory_ratio(self._cb, dimension)

    def save(self, path: str) -> None:
        if lib.gv_quant_codebook_save(self._cb, path.encode()) != 0:
            raise RuntimeError("Failed to save codebook")

    @classmethod
    def load(cls, path: str) -> "QuantCodebook":
        cb = lib.gv_quant_codebook_load(path.encode())
        if cb == ffi.NULL:
            raise RuntimeError("Failed to load codebook")
        return cls(cb)

    def close(self) -> None:
        if self._cb != ffi.NULL:
            lib.gv_quant_codebook_destroy(self._cb)
            self._cb = ffi.NULL


class FTLanguage(IntEnum):
    ENGLISH = 0
    GERMAN = 1
    FRENCH = 2
    SPANISH = 3
    ITALIAN = 4
    PORTUGUESE = 5
    AUTO = 6


@dataclass(frozen=True)
class FTConfig:
    language: FTLanguage = FTLanguage.ENGLISH
    enable_stemming: bool = True
    enable_phrase_match: bool = True
    use_blockmax_wand: bool = False
    block_size: int = 128


@dataclass(frozen=True)
class FTResult:
    doc_id: int
    score: float
    match_count: int


def _ft_config(config: Optional[FTConfig]) -> CData:
    """GV_FTConfig for ``config``, or the defaults."""
    c_cfg = ffi.new("GV_FTConfig *")
    lib.gv_ft_config_init(c_cfg)
    if config:
        c_cfg.language = config.language.value
        c_cfg.enable_stemming = 1 if config.enable_stemming else 0
        c_cfg.enable_phrase_match = 1 if config.enable_phrase_match else 0
        c_cfg.use_blockmax_wand = 1 if config.use_blockmax_wand else 0
        c_cfg.block_size = config.block_size
    return c_cfg


class FTIndex(_AutoClose):
    def __init__(self, config: Optional[FTConfig] = None):
        self._idx = None
        self._idx = lib.gv_ft_create(_ft_config(config))
        if self._idx == ffi.NULL:
            raise RuntimeError("Failed to create full-text index")

    def close(self) -> None:
        if self._idx != ffi.NULL:
            lib.gv_ft_destroy(self._idx)
            self._idx = ffi.NULL

    def add_document(self, doc_id: int, text: str) -> None:
        if lib.gv_ft_add_document(self._idx, doc_id, text.encode()) != 0:
            raise RuntimeError("Failed to add document")

    def remove_document(self, doc_id: int) -> None:
        lib.gv_ft_remove_document(self._idx, doc_id)

    def search(self, query: str, limit: int = 10) -> list[FTResult]:
        results = ffi.new("GV_FTResult[]", limit)
        rc = lib.gv_ft_search(self._idx, query.encode(), limit, results)
        if rc < 0:
            raise RuntimeError("Full-text search failed")
        out = [FTResult(results[i].doc_id, results[i].score, results[i].match_count) for i in range(rc)]
        lib.gv_ft_free_results(results, rc)
        return out

    def search_phrase(self, phrase: str, limit: int = 10) -> list[FTResult]:
        results = ffi.new("GV_FTResult[]", limit)
        rc = lib.gv_ft_search_phrase(self._idx, phrase.encode(), limit, results)
        if rc < 0:
            raise RuntimeError("Phrase search failed")
        out = [FTResult(results[i].doc_id, results[i].score, results[i].match_count) for i in range(rc)]
        lib.gv_ft_free_results(results, rc)
        return out

    @property
    def doc_count(self) -> int:
        return lib.gv_ft_doc_count(self._idx)

    def save(self, path: str) -> None:
        if lib.gv_ft_save(self._idx, path.encode()) != 0:
            raise RuntimeError("Failed to save full-text index")

    @classmethod
    def load(cls, path: str) -> "FTIndex":
        idx = lib.gv_ft_load(path.encode())
        if idx == ffi.NULL:
            raise RuntimeError("Failed to load full-text index")
        obj = cls.__new__(cls)
        obj._idx = idx
        return obj


def ft_stem(word: str, language: FTLanguage = FTLanguage.ENGLISH) -> str:
    out = ffi.new("char[256]")
    if lib.gv_ft_stem(word.encode(), language.value, out, 256) != 0:
        return word
    return ffi.string(out).decode()


@dataclass(frozen=True)
class ONNXConfig:
    model_path: str = ""
    num_threads: int = 1
    use_gpu: bool = False
    max_batch_size: int = 32
    optimization_level: int = 1


class ONNXModel(_AutoClose):
    def __init__(self, config: ONNXConfig):
        _ka: list = []
        c_cfg = ffi.new("GV_ONNXConfig *")
        c_cfg.model_path = _cstr(config.model_path, _ka) if config.model_path else ffi.NULL
        c_cfg.num_threads = config.num_threads
        c_cfg.use_gpu = 1 if config.use_gpu else 0
        c_cfg.max_batch_size = config.max_batch_size
        c_cfg.optimization_level = config.optimization_level
        self._model = lib.gv_onnx_load(c_cfg)
        if self._model == ffi.NULL:
            raise RuntimeError("Failed to load ONNX model")

    def close(self) -> None:
        if self._model != ffi.NULL:
            lib.gv_onnx_destroy(self._model)
            self._model = ffi.NULL

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        c_docs = [ffi.new("char[]", d.encode()) for d in documents]
        c_docs_arr = ffi.new("const char *[]", c_docs)
        scores = ffi.new("float[]", len(documents))
        if lib.gv_onnx_rerank(self._model, query.encode(), c_docs_arr, len(documents), scores) != 0:
            raise RuntimeError("ONNX rerank failed")
        return [scores[i] for i in range(len(documents))]

    def embed(self, texts: Sequence[str], dimension: int) -> list[list[float]]:
        c_texts = [ffi.new("char[]", t.encode()) for t in texts]
        c_texts_arr = ffi.new("const char *[]", c_texts)
        embeddings = ffi.new("float[]", len(texts) * dimension)
        if lib.gv_onnx_embed(self._model, c_texts_arr, len(texts), embeddings, dimension) != 0:
            raise RuntimeError("ONNX embed failed")
        return [[embeddings[i * dimension + j] for j in range(dimension)] for i in range(len(texts))]

    @staticmethod
    def available() -> bool:
        return lib.gv_onnx_available() == 1


class AgentType(IntEnum):
    QUERY = 0
    TRANSFORM = 1
    PERSONALIZE = 2


@dataclass(frozen=True)
class AgentConfig:
    agent_type: AgentType = AgentType.QUERY
    llm_provider: str = "openai"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    max_retries: int = 3
    system_prompt_override: Optional[str] = None


@dataclass(frozen=True)
class AgentResult:
    success: bool
    response_text: str
    result_indices: list[int]
    result_distances: list[float]
    generated_filter: str
    error_message: str


class Agent(_AutoClose):
    def __init__(self, db: "Database", config: AgentConfig):
        _ka: list = []
        c_cfg = ffi.new("GV_AgentConfig *")
        c_cfg.agent_type = config.agent_type.value
        c_cfg.llm_provider = _cstr(config.llm_provider, _ka)
        c_cfg.api_key = _cstr(config.api_key, _ka) if config.api_key else ffi.NULL
        c_cfg.model = _cstr(config.model, _ka) if config.model else ffi.NULL
        c_cfg.temperature = config.temperature
        c_cfg.max_retries = config.max_retries
        c_cfg.system_prompt_override = _cstr(config.system_prompt_override, _ka) if config.system_prompt_override else ffi.NULL
        self._db = db
        self._agent = lib.gv_agent_create(db._db, c_cfg)
        if self._agent == ffi.NULL:
            raise RuntimeError("Failed to create agent")
        _depend(self, "db", db)

    def close(self) -> None:
        if self._agent != ffi.NULL:
            lib.gv_agent_destroy(self._agent)
            self._agent = ffi.NULL

    def query(self, natural_language_query: str, k: int = 10) -> AgentResult:
        r = lib.gv_agent_query(self._agent, natural_language_query.encode(), k)
        return self._parse_result(r)

    def transform(self, instruction: str) -> AgentResult:
        r = lib.gv_agent_transform(self._agent, instruction.encode())
        return self._parse_result(r)

    def personalize(self, query: str, user_profile_json: str, k: int = 10) -> AgentResult:
        r = lib.gv_agent_personalize(self._agent, query.encode(), user_profile_json.encode(), k)
        return self._parse_result(r)

    def set_schema_hint(self, schema_json: str) -> None:
        lib.gv_agent_set_schema_hint(self._agent, schema_json.encode())

    def _parse_result(self, r: CData) -> AgentResult:
        if r == ffi.NULL:
            return AgentResult(False, "", [], [], "", "Null result")
        res = AgentResult(
            success=bool(r.success),
            response_text=_str(r.response_text),
            result_indices=[r.result_indices[i] for i in range(r.result_count)] if r.result_indices != ffi.NULL else [],
            result_distances=[r.result_distances[i] for i in range(r.result_count)] if r.result_distances != ffi.NULL else [],
            generated_filter=_str(r.generated_filter),
            error_message=_str(r.error_message),
        )
        lib.gv_agent_free_result(r)
        return res


@dataclass(frozen=True)
class MuveraConfig:
    token_dimension: int = 128
    num_projections: int = 16
    output_dimension: int = 0
    seed: int = 42
    normalize: bool = True


class MuveraEncoder(_AutoClose):
    def __init__(self, config: Optional[MuveraConfig] = None):
        c_cfg = ffi.new("GV_MuveraConfig *")
        lib.gv_muvera_config_init(c_cfg)
        if config:
            c_cfg.token_dimension = config.token_dimension
            c_cfg.num_projections = config.num_projections
            c_cfg.output_dimension = config.output_dimension
            c_cfg.seed = config.seed
            c_cfg.normalize = 1 if config.normalize else 0
        self._enc = lib.gv_muvera_create(c_cfg)
        if self._enc == ffi.NULL:
            raise RuntimeError("Failed to create MUVERA encoder")
        self._token_dimension = c_cfg.token_dimension or MuveraConfig.token_dimension

    def close(self) -> None:
        if self._enc != ffi.NULL:
            lib.gv_muvera_destroy(self._enc)
            self._enc = ffi.NULL

    def encode(self, tokens: Sequence[Sequence[float]]) -> list[float]:
        num = len(tokens)
        c_tokens = _float_rows(tokens, self._token_dimension)
        out_dim = lib.gv_muvera_output_dimension(self._enc)
        output = ffi.new("float[]", out_dim)
        if lib.gv_muvera_encode(self._enc, c_tokens, num, output) != 0:
            raise RuntimeError("MUVERA encode failed")
        return [output[i] for i in range(out_dim)]

    @property
    def output_dimension(self) -> int:
        return lib.gv_muvera_output_dimension(self._enc)

    def save(self, path: str) -> None:
        if lib.gv_muvera_save(self._enc, path.encode()) != 0:
            raise RuntimeError("Failed to save MUVERA encoder")

    @classmethod
    def load(cls, path: str) -> "MuveraEncoder":
        enc = lib.gv_muvera_load(path.encode())
        if enc == ffi.NULL:
            raise RuntimeError("Failed to load MUVERA encoder")
        obj = cls.__new__(cls)
        obj._enc = enc
        obj._token_dimension = _saved_dimension(path, len(b"GV_MUVR"))
        return obj


class SSOProvider(IntEnum):
    OIDC = 0
    SAML = 1


@dataclass(frozen=True)
class SSOConfig:
    provider: SSOProvider = SSOProvider.OIDC
    issuer_url: str = ""
    client_id: str = ""
    client_secret: str = ""
    redirect_uri: str = ""
    saml_metadata_url: str = ""
    saml_entity_id: str = ""
    oidc_rsa_public_key_pem: str = ""
    saml_idp_cert_pem: str = ""
    verify_ssl: bool = True
    token_ttl: int = 3600
    allowed_groups: str = ""
    admin_groups: str = ""


@dataclass(frozen=True)
class SSOToken:
    subject: str
    email: str
    name: str
    groups: list[str]
    issued_at: int
    expires_at: int
    is_admin: bool


class SSOManager(_AutoClose):
    def __init__(self, config: SSOConfig):
        if config.provider == SSOProvider.OIDC and (not config.issuer_url or not config.client_id):
            raise ValueError("OIDC SSO requires issuer_url and client_id")
        _ka: list = []
        c_cfg = ffi.new("GV_SSOConfig *")
        c_cfg.provider = config.provider.value
        c_cfg.issuer_url = _cstr(config.issuer_url, _ka) if config.issuer_url else ffi.NULL
        c_cfg.client_id = _cstr(config.client_id, _ka) if config.client_id else ffi.NULL
        c_cfg.client_secret = _cstr(config.client_secret, _ka) if config.client_secret else ffi.NULL
        c_cfg.redirect_uri = _cstr(config.redirect_uri, _ka) if config.redirect_uri else ffi.NULL
        c_cfg.saml_metadata_url = _cstr(config.saml_metadata_url, _ka) if config.saml_metadata_url else ffi.NULL
        c_cfg.saml_entity_id = _cstr(config.saml_entity_id, _ka) if config.saml_entity_id else ffi.NULL
        c_cfg.oidc_rsa_public_key_pem = (
            _cstr(config.oidc_rsa_public_key_pem, _ka) if config.oidc_rsa_public_key_pem else ffi.NULL
        )
        c_cfg.saml_idp_cert_pem = _cstr(config.saml_idp_cert_pem, _ka) if config.saml_idp_cert_pem else ffi.NULL
        c_cfg.disable_tls_verify = 0 if config.verify_ssl else 1
        c_cfg.token_ttl = config.token_ttl
        c_cfg.allowed_groups = _cstr(config.allowed_groups, _ka) if config.allowed_groups else ffi.NULL
        c_cfg.admin_groups = _cstr(config.admin_groups, _ka) if config.admin_groups else ffi.NULL
        self._mgr = lib.gv_sso_create(c_cfg)
        self._ka = _ka
        if self._mgr == ffi.NULL:
            raise RuntimeError(
                "Failed to create SSO manager. "
                "This feature requires libcurl - recompile the library with libcurl-dev installed."
            )

    def close(self) -> None:
        mgr = getattr(self, "_mgr", ffi.NULL)
        if mgr != ffi.NULL:
            lib.gv_sso_destroy(mgr)
            self._mgr = ffi.NULL

    def discover(self) -> None:
        if lib.gv_sso_discover(self._mgr) != 0:
            raise RuntimeError("SSO discovery failed")

    def get_auth_url(self, state: str = "", nonce: str | None = None) -> str:
        """Authorization URL; pass *nonce* to bind the id_token to this login (then validate with it)."""
        buf = ffi.new("char[4096]")
        if nonce is None:
            rc = lib.gv_sso_get_auth_url(self._mgr, state.encode(), buf, 4096)
        else:
            rc = lib.gv_sso_get_auth_url_nonce(self._mgr, state.encode(), nonce.encode(), buf, 4096)
        if rc != 0:
            raise RuntimeError("Failed to get auth URL")
        return ffi.string(buf).decode()

    def exchange_code(self, auth_code: str, nonce: str | None = None) -> SSOToken:
        if nonce is None:
            tok = lib.gv_sso_exchange_code(self._mgr, auth_code.encode())
        else:
            tok = lib.gv_sso_exchange_code_nonce(self._mgr, auth_code.encode(), nonce.encode())
        if tok == ffi.NULL:
            raise RuntimeError("Authorization code exchange failed")
        return self._parse_token(tok)

    def validate_token(self, token_string: str, nonce: str | None = None) -> SSOToken:
        if nonce is None:
            tok = lib.gv_sso_validate_token(self._mgr, token_string.encode())
        else:
            tok = lib.gv_sso_validate_token_nonce(self._mgr, token_string.encode(), nonce.encode())
        if tok == ffi.NULL:
            raise RuntimeError("Token validation failed")
        return self._parse_token(tok)

    def has_group(self, token: SSOToken, group: str) -> bool:
        return group in token.groups

    def _parse_token(self, tok: CData) -> SSOToken:
        groups = []
        for i in range(tok.group_count):
            groups.append(ffi.string(tok.groups[i]).decode())
        result = SSOToken(
            subject=_str(tok.subject),
            email=_str(tok.email),
            name=_str(tok.name),
            groups=groups,
            issued_at=tok.issued_at,
            expires_at=tok.expires_at,
            is_admin=bool(tok.is_admin),
        )
        lib.gv_sso_free_token(tok)
        return result


class TenantTier(IntEnum):
    SHARED = 0
    DEDICATED = 1
    PREMIUM = 2


@dataclass(frozen=True)
class TierThresholds:
    shared_max_vectors: int = 100000
    dedicated_max_vectors: int = 10000000
    shared_max_memory_mb: int = 512
    dedicated_max_memory_mb: int = 8192


@dataclass(frozen=True)
class TieredTenantConfig:
    thresholds: TierThresholds = TierThresholds()
    auto_promote: bool = True
    auto_demote: bool = False
    max_shared_tenants: int = 1000
    max_total_tenants: int = 10000


@dataclass(frozen=True)
class TenantInfo:
    tenant_id: str
    tier: TenantTier
    vector_count: int
    memory_bytes: int
    created_at: int
    last_active: int
    qps_avg: float


class TieredManager(_AutoClose):
    def __init__(self, config: Optional[TieredTenantConfig] = None):
        c_cfg = ffi.new("GV_TieredTenantConfig *")
        lib.gv_tiered_config_init(c_cfg)
        if config:
            c_cfg.thresholds.shared_max_vectors = config.thresholds.shared_max_vectors
            c_cfg.thresholds.dedicated_max_vectors = config.thresholds.dedicated_max_vectors
            c_cfg.thresholds.shared_max_memory_mb = config.thresholds.shared_max_memory_mb
            c_cfg.thresholds.dedicated_max_memory_mb = config.thresholds.dedicated_max_memory_mb
            c_cfg.auto_promote = 1 if config.auto_promote else 0
            c_cfg.auto_demote = 1 if config.auto_demote else 0
            c_cfg.max_shared_tenants = config.max_shared_tenants
            c_cfg.max_total_tenants = config.max_total_tenants
        self._mgr = lib.gv_tiered_create(c_cfg)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create tiered manager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_tiered_destroy(self._mgr)
            self._mgr = ffi.NULL

    def add_tenant(self, tenant_id: str, tier: TenantTier = TenantTier.SHARED) -> None:
        if lib.gv_tiered_add_tenant(self._mgr, tenant_id.encode(), tier.value) != 0:
            raise RuntimeError(f"Failed to add tenant: {tenant_id}")

    def remove_tenant(self, tenant_id: str) -> None:
        lib.gv_tiered_remove_tenant(self._mgr, tenant_id.encode())

    def promote(self, tenant_id: str, new_tier: TenantTier) -> None:
        if lib.gv_tiered_promote(self._mgr, tenant_id.encode(), new_tier.value) != 0:
            raise RuntimeError(f"Failed to promote tenant: {tenant_id}")

    def get_info(self, tenant_id: str) -> TenantInfo:
        info = ffi.new("GV_TenantInfo *")
        if lib.gv_tiered_get_info(self._mgr, tenant_id.encode(), info) != 0:
            raise RuntimeError(f"Tenant not found: {tenant_id}")
        return TenantInfo(
            tenant_id=ffi.string(info.tenant_id).decode(),
            tier=TenantTier(info.tier),
            vector_count=info.vector_count,
            memory_bytes=info.memory_bytes,
            created_at=info.created_at,
            last_active=info.last_active,
            qps_avg=info.qps_avg,
        )

    def record_usage(self, tenant_id: str, vectors_delta: int = 0, memory_delta: int = 0) -> None:
        lib.gv_tiered_record_usage(self._mgr, tenant_id.encode(), vectors_delta, memory_delta)

    @property
    def tenant_count(self) -> int:
        return lib.gv_tiered_tenant_count(self._mgr)

    def save(self, path: str) -> None:
        if lib.gv_tiered_save(self._mgr, path.encode()) != 0:
            raise RuntimeError("Failed to save tiered manager")

    @classmethod
    def load(cls, path: str) -> "TieredManager":
        mgr = lib.gv_tiered_load(path.encode())
        if mgr == ffi.NULL:
            raise RuntimeError("Failed to load tiered manager")
        obj = cls.__new__(cls)
        obj._mgr = mgr
        return obj


@dataclass(frozen=True)
class InferenceConfig:
    embed_provider: str = "openai"
    api_key: str = ""
    model: str = ""
    dimension: int = 0
    distance_type: DistanceType = DistanceType.COSINE
    cache_size: int = 1024


@dataclass(frozen=True)
class InferenceResult:
    index: int
    distance: float
    text: str
    metadata_json: str


class InferenceEngine(_AutoClose):
    def __init__(self, db: "Database", config: Optional[InferenceConfig] = None):
        _ka: list = []
        c_cfg = ffi.new("GV_InferenceConfig *")
        lib.gv_inference_config_init(c_cfg)
        if config:
            c_cfg.embed_provider = _cstr(config.embed_provider, _ka)
            c_cfg.api_key = _cstr(config.api_key, _ka) if config.api_key else ffi.NULL
            c_cfg.model = _cstr(config.model, _ka) if config.model else ffi.NULL
            if config.dimension > 0:
                c_cfg.dimension = config.dimension
            c_cfg.distance_type = config.distance_type.value
            c_cfg.cache_size = config.cache_size
        self._db = db
        self._eng = lib.gv_inference_create(db._db, c_cfg)
        if self._eng == ffi.NULL:
            raise RuntimeError("Failed to create inference engine")
        _depend(self, "db", db)

    def close(self) -> None:
        if self._eng != ffi.NULL:
            lib.gv_inference_destroy(self._eng)
            self._eng = ffi.NULL

    def add(self, text: str, metadata_json: str = "{}") -> None:
        if lib.gv_inference_add(self._eng, text.encode(), metadata_json.encode()) < 0:
            raise RuntimeError("Failed to add text")

    def search(self, query_text: str, k: int = 10) -> list[InferenceResult]:
        results = ffi.new("GV_InferenceResult[]", k)
        rc = lib.gv_inference_search(self._eng, query_text.encode(), k, results)
        if rc < 0:
            raise RuntimeError("Inference search failed")
        out = []
        for i in range(rc):
            out.append(InferenceResult(
                results[i].index, results[i].distance,
                _str(results[i].text),
                _str(results[i].metadata_json),
            ))
        lib.gv_inference_free_results(results, rc)
        return out
class JSONPathType(IntEnum):
    STRING = 0
    INT = 1
    FLOAT = 2
    BOOL = 3


@dataclass(frozen=True)
class JSONPathConfig:
    path: str
    type: JSONPathType = JSONPathType.STRING


class JSONPathIndex(_AutoClose):
    def __init__(self) -> None:
        self._idx = lib.gv_json_index_create()
        if self._idx == ffi.NULL:
            raise RuntimeError("Failed to create JSON path index")

    def close(self) -> None:
        if self._idx != ffi.NULL:
            lib.gv_json_index_destroy(self._idx)
            self._idx = ffi.NULL

    def add_path(self, config: JSONPathConfig) -> None:
        _ka: list = []
        c_cfg = ffi.new("GV_JSONPathConfig *")
        c_cfg.path = _cstr(config.path, _ka)
        c_cfg.type = config.type.value
        if lib.gv_json_index_add_path(self._idx, c_cfg) != 0:
            raise RuntimeError(f"Failed to add path: {config.path}")

    def insert(self, vector_index: int, json_str: str) -> None:
        if lib.gv_json_index_insert(self._idx, vector_index, json_str.encode()) != 0:
            raise RuntimeError("Failed to insert into JSON index")

    def remove(self, vector_index: int) -> None:
        lib.gv_json_index_remove(self._idx, vector_index)

    def lookup_string(self, path: str, value: str, max_count: int = 100) -> list[int]:
        out = ffi.new("size_t[]", max_count)
        rc = lib.gv_json_index_lookup_string(self._idx, path.encode(), value.encode(), out, max_count)
        if rc < 0:
            return []
        return [out[i] for i in range(rc)]

    def lookup_int_range(self, path: str, min_val: int, max_val: int, max_count: int = 100) -> list[int]:
        out = ffi.new("size_t[]", max_count)
        rc = lib.gv_json_index_lookup_int_range(self._idx, path.encode(), min_val, max_val, out, max_count)
        if rc < 0:
            return []
        return [out[i] for i in range(rc)]

    def lookup_float_range(self, path: str, min_val: float, max_val: float, max_count: int = 100) -> list[int]:
        out = ffi.new("size_t[]", max_count)
        rc = lib.gv_json_index_lookup_float_range(self._idx, path.encode(), min_val, max_val, out, max_count)
        if rc < 0:
            return []
        return [out[i] for i in range(rc)]

    def count(self, path: str) -> int:
        return lib.gv_json_index_count(self._idx, path.encode())

    def save(self, path: str) -> None:
        if lib.gv_json_index_save(self._idx, path.encode()) != 0:
            raise RuntimeError("Failed to save JSON path index")

    @classmethod
    def load(cls, path: str) -> "JSONPathIndex":
        idx = lib.gv_json_index_load(path.encode())
        if idx == ffi.NULL:
            raise RuntimeError("Failed to load JSON path index")
        obj = cls.__new__(cls)
        obj._idx = idx
        return obj


class CDCEventType(IntEnum):
    INSERT = 0
    UPDATE = 1
    DELETE = 2
    SNAPSHOT = 3
    ALL = 4


@dataclass(frozen=True)
class CDCEvent:
    sequence_number: int
    type: CDCEventType
    vector_index: int
    timestamp: int
    dimension: int
    metadata_json: str


@dataclass(frozen=True)
class CDCConfig:
    ring_buffer_size: int = 4096
    persist_to_file: bool = False
    log_path: str = ""
    max_log_size_mb: int = 100
    include_vector_data: bool = False


@dataclass(frozen=True)
class CDCCursor:
    sequence_number: int


class CDCStream(_AutoClose):
    def __init__(self, config: Optional[CDCConfig] = None):
        c_cfg = ffi.new("GV_CDCConfig *")
        lib.gv_cdc_config_init(c_cfg)
        _ka: list = []
        if config:
            c_cfg.ring_buffer_size = config.ring_buffer_size
            c_cfg.persist_to_file = 1 if config.persist_to_file else 0
            c_cfg.log_path = _cstr(config.log_path, _ka) if config.log_path else ffi.NULL
            c_cfg.max_log_size_mb = config.max_log_size_mb
            c_cfg.include_vector_data = 1 if config.include_vector_data else 0
        self._stream = lib.gv_cdc_create(c_cfg)
        if self._stream == ffi.NULL:
            raise RuntimeError("Failed to create CDC stream")

    def close(self) -> None:
        if self._stream != ffi.NULL:
            lib.gv_cdc_destroy(self._stream)
            self._stream = ffi.NULL

    def get_cursor(self) -> CDCCursor:
        c = lib.gv_cdc_get_cursor(self._stream)
        return CDCCursor(c.sequence_number)

    def poll(self, cursor: CDCCursor, max_events: int = 100) -> tuple[list[CDCEvent], CDCCursor]:
        c_cursor = ffi.new("GV_CDCCursor *")
        c_cursor.sequence_number = cursor.sequence_number
        events = ffi.new("GV_CDCEvent[]", max_events)
        rc = lib.gv_cdc_poll(self._stream, c_cursor, events, max_events)
        if rc < 0:
            raise RuntimeError("CDC poll failed")
        out = []
        for i in range(rc):
            out.append(CDCEvent(
                events[i].sequence_number, CDCEventType(events[i].type),
                events[i].vector_index, events[i].timestamp, events[i].dimension,
                _str(events[i].metadata_json),
            ))
        return out, CDCCursor(c_cursor.sequence_number)

    def pending_count(self, cursor: CDCCursor) -> int:
        c_cursor = ffi.new("GV_CDCCursor *")
        c_cursor.sequence_number = cursor.sequence_number
        return lib.gv_cdc_pending_count(self._stream, c_cursor)


class EmbeddedIndexType(IntEnum):
    FLAT = 0
    HNSW = 1
    LSH = 2


@dataclass(frozen=True)
class EmbeddedConfig:
    dimension: int = 128
    index_type: EmbeddedIndexType = EmbeddedIndexType.HNSW
    max_vectors: int = 100000
    memory_limit_mb: int = 256
    mmap_storage: bool = False
    storage_path: str = ""
    quantize: bool = False


@dataclass(frozen=True)
class EmbeddedResult:
    index: int
    distance: float


class EmbeddedDB(_AutoClose):
    def __init__(self, config: Optional[EmbeddedConfig] = None):
        self._db = None
        _ka: list = []
        c_cfg = ffi.new("GV_EmbeddedConfig *")
        lib.gv_embedded_config_init(c_cfg)
        if config:
            c_cfg.dimension = config.dimension
            c_cfg.index_type = config.index_type.value
            c_cfg.max_vectors = config.max_vectors
            c_cfg.memory_limit_mb = config.memory_limit_mb
            c_cfg.mmap_storage = 1 if config.mmap_storage else 0
            c_cfg.storage_path = _cstr(config.storage_path, _ka) if config.storage_path else ffi.NULL
            c_cfg.quantize = 1 if config.quantize else 0
        self._db = lib.gv_embedded_open(c_cfg)
        if self._db == ffi.NULL:
            raise RuntimeError("Failed to open embedded database")
        self._dimension = c_cfg.dimension

    def close(self) -> None:
        if self._db != ffi.NULL:
            lib.gv_embedded_close(self._db)
            self._db = ffi.NULL

    def add(self, vector: Sequence[float]) -> int:
        c_vec = _float_rows([vector], self._dimension)
        rc = lib.gv_embedded_add(self._db, c_vec)
        if rc < 0:
            raise RuntimeError("Failed to add vector")
        return rc

    def search(self, query: Sequence[float], k: int = 10, distance: DistanceType = DistanceType.EUCLIDEAN) -> list[EmbeddedResult]:
        c_q = _float_rows([query], self._dimension)
        results = ffi.new("GV_EmbeddedResult[]", k)
        rc = lib.gv_embedded_search(self._db, c_q, k, distance.value, results)
        if rc < 0:
            raise RuntimeError("Embedded search failed")
        return [EmbeddedResult(results[i].index, results[i].distance) for i in range(rc)]

    def delete(self, index: int) -> None:
        lib.gv_embedded_delete(self._db, index)

    @property
    def count(self) -> int:
        return lib.gv_embedded_count(self._db)

    @property
    def memory_usage(self) -> int:
        return lib.gv_embedded_memory_usage(self._db)

    def compact(self) -> None:
        lib.gv_embedded_compact(self._db)

    def save(self, path: str) -> None:
        if lib.gv_embedded_save(self._db, path.encode()) != 0:
            raise RuntimeError("Failed to save embedded database")

    @classmethod
    def load(cls, path: str) -> "EmbeddedDB":
        db = lib.gv_embedded_load(path.encode())
        if db == ffi.NULL:
            raise RuntimeError("Failed to load embedded database")
        obj = cls.__new__(cls)
        obj._db = db
        obj._dimension = _saved_dimension(path, len(b"GVEM"))
        return obj


class ConditionType(IntEnum):
    VERSION_EQ = 0
    VERSION_LT = 1
    METADATA_EQ = 2
    METADATA_EXISTS = 3
    METADATA_NOT_EXISTS = 4
    NOT_DELETED = 5


class ConditionalResult(IntEnum):
    OK = 0
    FAILED = -1
    NOT_FOUND = -2
    CONFLICT = -3


@dataclass(frozen=True)
class Condition:
    type: ConditionType
    field_name: str = ""
    field_value: str = ""
    version: int = 0


def _conditions(conditions: Sequence[Condition], keep: list) -> CData:
    return ffi.new("GV_Condition[]", [{
        "type": cond.type.value,
        "field_name": _cstr(cond.field_name, keep),
        "field_value": _cstr(cond.field_value, keep),
        "version": cond.version,
    } for cond in conditions])


class CondManager(_AutoClose):
    def __init__(self, db: "Database"):
        self._db = db
        self._mgr = lib.gv_cond_create(db._db)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create conditional manager")
        _depend(self, "db", db)

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_cond_destroy(self._mgr)
            self._mgr = ffi.NULL

    def update_vector(self, index: int, new_data: Sequence[float], conditions: Sequence[Condition]) -> ConditionalResult:
        c_data = ffi.new("float[]", list(new_data))
        keep: list = []
        c_conds = _conditions(conditions, keep)
        return ConditionalResult(lib.gv_cond_update_vector(self._mgr, index, c_data, len(new_data), c_conds, len(conditions)))

    def update_metadata(self, index: int, key: str, value: str, conditions: Sequence[Condition]) -> ConditionalResult:
        keep: list = []
        c_conds = _conditions(conditions, keep)
        return ConditionalResult(lib.gv_cond_update_metadata(self._mgr, index, key.encode(), value.encode(), c_conds, len(conditions)))

    def delete(self, index: int, conditions: Sequence[Condition]) -> ConditionalResult:
        keep: list = []
        c_conds = _conditions(conditions, keep)
        return ConditionalResult(lib.gv_cond_delete(self._mgr, index, c_conds, len(conditions)))

    def get_version(self, index: int) -> int:
        return lib.gv_cond_get_version(self._mgr, index)

    def migrate_embedding(self, index: int, new_embedding: Sequence[float], expected_version: int) -> ConditionalResult:
        c_data = ffi.new("float[]", list(new_embedding))
        return ConditionalResult(lib.gv_cond_migrate_embedding(self._mgr, index, c_data, len(new_embedding), expected_version))


@dataclass(frozen=True)
class TimeTravelConfig:
    max_versions: int = 1000
    max_storage_mb: int = 512
    auto_gc: bool = True
    gc_keep_count: int = 100


@dataclass(frozen=True)
class TTVersionEntry:
    version_id: int
    timestamp: int
    vector_count: int
    description: str


class TimeTravelManager(_AutoClose):
    def __init__(self, config: Optional[TimeTravelConfig] = None):
        c_cfg = ffi.new("GV_TimeTravelConfig *")
        lib.gv_tt_config_init(c_cfg)
        if config:
            c_cfg.max_versions = config.max_versions
            c_cfg.max_storage_mb = config.max_storage_mb
            c_cfg.auto_gc = 1 if config.auto_gc else 0
            c_cfg.gc_keep_count = config.gc_keep_count
        self._mgr = lib.gv_tt_create(c_cfg)
        if self._mgr == ffi.NULL:
            raise RuntimeError("Failed to create time-travel manager")

    def close(self) -> None:
        if self._mgr != ffi.NULL:
            lib.gv_tt_destroy(self._mgr)
            self._mgr = ffi.NULL

    def record_insert(self, index: int, vector: Sequence[float]) -> int:
        c_vec = ffi.new("float[]", list(vector))
        return lib.gv_tt_record_insert(self._mgr, index, c_vec, len(vector))

    def record_update(self, index: int, old_vector: Sequence[float], new_vector: Sequence[float]) -> int:
        _check_dim(new_vector, len(old_vector))
        c_old = ffi.new("float[]", list(old_vector))
        c_new = ffi.new("float[]", list(new_vector))
        return lib.gv_tt_record_update(self._mgr, index, c_old, c_new, len(old_vector))

    def record_delete(self, index: int, vector: Sequence[float]) -> int:
        c_vec = ffi.new("float[]", list(vector))
        return lib.gv_tt_record_delete(self._mgr, index, c_vec, len(vector))

    def query_at_version(self, version_id: int, index: int, dimension: int) -> list[float] | None:
        """The vector as of ``version_id``; None when it did not exist then."""
        output = ffi.new("float[]", dimension)
        found = lib.gv_tt_query_at_version(self._mgr, version_id, index, output, dimension)
        if found < 0:
            raise RuntimeError("Failed to query at version")
        return [output[i] for i in range(dimension)] if found else None

    def query_at_timestamp(self, timestamp: int, index: int, dimension: int) -> list[float] | None:
        """The vector as of ``timestamp``; None when it did not exist then."""
        output = ffi.new("float[]", dimension)
        found = lib.gv_tt_query_at_timestamp(self._mgr, timestamp, index, output, dimension)
        if found < 0:
            raise RuntimeError("Failed to query at timestamp")
        return [output[i] for i in range(dimension)] if found else None

    @property
    def current_version(self) -> int:
        return lib.gv_tt_current_version(self._mgr)

    def list_versions(self, max_count: int = 100) -> list[TTVersionEntry]:
        entries = ffi.new("GV_VersionEntry[]", max_count)
        rc = lib.gv_tt_list_versions(self._mgr, entries, max_count)
        if rc < 0:
            return []
        return [TTVersionEntry(entries[i].version_id, entries[i].timestamp, entries[i].vector_count,
                               ffi.string(entries[i].description).decode()) for i in range(rc)]

    def gc(self) -> None:
        lib.gv_tt_gc(self._mgr)

    def save(self, path: str) -> None:
        if lib.gv_tt_save(self._mgr, path.encode()) != 0:
            raise RuntimeError("Failed to save time-travel data")

    @classmethod
    def load(cls, path: str) -> "TimeTravelManager":
        mgr = lib.gv_tt_load(path.encode())
        if mgr == ffi.NULL:
            raise RuntimeError("Failed to load time-travel data")
        obj = cls.__new__(cls)
        obj._mgr = mgr
        return obj


class MediaType(IntEnum):
    IMAGE = 0
    AUDIO = 1
    VIDEO = 2
    DOCUMENT = 3
    BLOB = 4


@dataclass(frozen=True)
class MediaConfig:
    storage_dir: str = "/tmp/gv_media"
    max_blob_size_mb: int = 100
    deduplicate: bool = True
    compress_blobs: bool = False


@dataclass(frozen=True)
class MediaEntry:
    vector_index: int
    type: MediaType
    filename: str
    file_size: int
    hash: str
    created_at: int
    mime_type: str


class MediaStore(_AutoClose):
    def __init__(self, config: Optional[MediaConfig] = None):
        _ka: list = []
        if config is None:
            config = MediaConfig()
        c_cfg = ffi.new("GV_MediaConfig *")
        lib.gv_media_config_init(c_cfg)
        c_cfg.storage_dir = _cstr(config.storage_dir, _ka)
        c_cfg.max_blob_size_mb = config.max_blob_size_mb
        c_cfg.deduplicate = 1 if config.deduplicate else 0
        c_cfg.compress_blobs = 1 if config.compress_blobs else 0
        self._store = lib.gv_media_create(c_cfg)
        if self._store == ffi.NULL:
            raise RuntimeError("Failed to create media store")

    def close(self) -> None:
        if self._store != ffi.NULL:
            lib.gv_media_destroy(self._store)
            self._store = ffi.NULL

    def store_blob(self, vector_index: int, media_type: MediaType, data: bytes, filename: str = "", mime_type: str = "") -> None:
        if lib.gv_media_store_blob(self._store, vector_index, media_type.value, data, len(data),
                                    filename.encode() if filename else ffi.NULL,
                                    mime_type.encode() if mime_type else ffi.NULL) != 0:
            raise RuntimeError("Failed to store blob")

    def store_file(self, vector_index: int, media_type: MediaType, file_path: str) -> None:
        if lib.gv_media_store_file(self._store, vector_index, media_type.value, file_path.encode()) != 0:
            raise RuntimeError("Failed to store file")

    def retrieve(self, vector_index: int, max_size: int = 10 * 1024 * 1024) -> bytes:
        buf = ffi.new("char[]", max_size)
        actual = ffi.new("size_t *")
        if lib.gv_media_retrieve(self._store, vector_index, buf, max_size, actual) != 0:
            raise RuntimeError("Failed to retrieve media")
        return bytes(ffi.buffer(buf, actual[0]))

    def get_info(self, vector_index: int) -> MediaEntry:
        entry = ffi.new("GV_MediaEntry *")
        if lib.gv_media_get_info(self._store, vector_index, entry) != 0:
            raise RuntimeError("Media entry not found")
        return MediaEntry(
            entry.vector_index, MediaType(entry.type),
            _str(entry.filename),
            entry.file_size,
            _str(entry.hash),
            entry.created_at,
            _str(entry.mime_type),
        )

    def delete(self, vector_index: int) -> None:
        lib.gv_media_delete(self._store, vector_index)

    def exists(self, vector_index: int) -> bool:
        return lib.gv_media_exists(self._store, vector_index) == 1

    @property
    def count(self) -> int:
        return lib.gv_media_count(self._store)

    @property
    def total_size(self) -> int:
        return lib.gv_media_total_size(self._store)

    def save(self, path: str) -> None:
        if lib.gv_media_save_index(self._store, path.encode()) != 0:
            raise RuntimeError("Failed to save media index")

    @classmethod
    def load(cls, index_path: str, storage_dir: str) -> "MediaStore":
        store = lib.gv_media_load_index(index_path.encode(), storage_dir.encode())
        if store == ffi.NULL:
            raise RuntimeError("Failed to load media index")
        obj = cls.__new__(cls)
        obj._store = store
        return obj


@dataclass
class SQLResult:
    indices: list[int]
    distances: list[float]
    metadata_jsons: list[str]
    row_count: int
    column_names: list[str]
    column_values: list[list[str]]


class SQLEngine(_AutoClose):
    def __init__(self, db: "Database"):
        self._db = db
        self._eng = lib.gv_sql_create(db._db)
        if self._eng == ffi.NULL:
            raise RuntimeError("Failed to create SQL engine")
        _depend(self, "db", db)

    def close(self) -> None:
        if self._eng != ffi.NULL:
            lib.gv_sql_destroy(self._eng)
            self._eng = ffi.NULL

    def execute(self, query: str) -> SQLResult:
        result = ffi.new("GV_SQLResult *")
        if lib.gv_sql_execute(self._eng, query.encode(), result) != 0:
            err = lib.gv_sql_last_error(self._eng)
            msg = ffi.string(err).decode() if err != ffi.NULL else "Unknown SQL error"
            raise RuntimeError(msg)
        indices = [result.indices[i] for i in range(result.row_count)] if result.indices != ffi.NULL else []
        distances = [result.distances[i] for i in range(result.row_count)] if result.distances != ffi.NULL else []
        metadata = []
        if result.metadata_jsons != ffi.NULL:
            for i in range(result.row_count):
                if result.metadata_jsons[i] != ffi.NULL:
                    metadata.append(ffi.string(result.metadata_jsons[i]).decode())
                else:
                    metadata.append("")
        columns = []
        if result.column_names != ffi.NULL:
            for i in range(result.column_count):
                if result.column_names[i] != ffi.NULL:
                    columns.append(ffi.string(result.column_names[i]).decode())
        cell_values: list[list[str]] = []
        if result.column_values != ffi.NULL and result.column_count > 0:
            for i in range(result.row_count):
                row_vals = []
                for j in range(result.column_count):
                    ptr = result.column_values[i * result.column_count + j]
                    row_vals.append(_str(ptr))
                cell_values.append(row_vals)
        out = SQLResult(indices, distances, metadata, result.row_count, columns, cell_values)
        lib.gv_sql_free_result(result)
        return out

    def explain(self, query: str) -> str:
        buf = ffi.new("char[4096]")
        if lib.gv_sql_explain(self._eng, query.encode(), buf, 4096) != 0:
            raise RuntimeError("SQL explain failed")
        return ffi.string(buf).decode()

    @property
    def last_error(self) -> str:
        err = lib.gv_sql_last_error(self._eng)
        return _str(err)


class PhaseType(IntEnum):
    ANN = 0
    RERANK_EXPR = 1
    RERANK_MMR = 2
    RERANK_CALLBACK = 3
    FILTER = 4


@dataclass(frozen=True)
class PhasedResult:
    index: int
    score: float
    phase_reached: int


@dataclass(frozen=True)
class PipelineStats:
    phase_count: int
    total_latency_ms: float
    input_counts: List[int] = field(default_factory=list)
    output_counts: List[int] = field(default_factory=list)
    latencies_ms: List[float] = field(default_factory=list)


class Pipeline(_Closeable):
    """Search in stages: a wide vector search, then phases that filter or rescore what is left.

    Start with :meth:`add_ann`; every phase returns the pipeline, so calls can be chained. Scores are
    distances (smaller is better) until a rescoring phase turns them into scores (larger is better).
    Closing the database closes the pipeline.
    """

    def __init__(self, db: "Database"):
        self._db = db
        self._keep: list[Any] = []
        self._failure: list[BaseException] = []
        self._bind()

    @_with_db
    def _bind(self) -> None:
        self._pipe = lib.gv_pipeline_create(self._db._db)
        if self._pipe == ffi.NULL:
            raise RuntimeError("Failed to create pipeline")
        _depend(self, "db", self._db)

    def close(self) -> None:
        if self._pipe != ffi.NULL:
            lib.gv_pipeline_destroy(self._pipe)
            self._pipe = ffi.NULL

    def __del__(self) -> None:
        if hasattr(self, "_pipe"):
            self.close()

    @_with_db
    def _add(self, kind: int, output_k: int, problem: str, **params: Any) -> "Pipeline":
        config = ffi.new("GV_PhaseConfig *", {"type": kind, "output_k": output_k, "params": params})
        count = self.phase_count
        if lib.gv_pipeline_add_phase(self._pipe, config) < 0:
            if count == 0 and kind != lib.GV_PHASE_ANN:
                problem = "the first phase must be add_ann"
            elif count >= 8:
                problem = "a pipeline holds at most 8 phases"
            raise ValueError(problem)
        return self

    def add_ann(self, k: int = 100, distance: DistanceType = DistanceType.EUCLIDEAN) -> "Pipeline":
        """Fetch the ``k`` nearest rows; the first phase."""
        return self._add(lib.GV_PHASE_ANN, k, "cannot add the phase", ann={"distance_type": int(distance)})

    def add_filter(self, filter_expr: str | dict[str, Any]) -> "Pipeline":
        """Keep the rows whose metadata matches a filter expression or ``where`` dict."""
        text = ffi.new("char[]", _filter_text(filter_expr))
        return self._add(lib.GV_PHASE_FILTER, 0, f"invalid filter {filter_expr!r}", filter={"filter_expr": text})

    def add_expression(self, expression: str, k: int = 0) -> "Pipeline":
        """Rescore with an expression such as ``"0.7 * _score + 0.3 * popularity"`` and keep the best ``k``.

        ``_score`` is the similarity or score so far; any other name reads that metadata field as a number,
        0 when missing. ``k`` 0 keeps every row.
        """
        text = ffi.new("char[]", expression.encode())
        return self._add(lib.GV_PHASE_RERANK_EXPR, k, f"invalid expression {expression!r}",
                         expr={"expression": text})

    def add_mmr(self, k: int = 0, relevance: float = 0.7) -> "Pipeline":
        """Reorder for variety and keep ``k``: ``relevance`` 1 ignores variety, 0 ignores relevance."""
        return self._add(lib.GV_PHASE_RERANK_MMR, k, "cannot add the phase", mmr={"lambda": relevance})

    def add_callback(self, score: Callable[[int, float], float], k: int = 0) -> "Pipeline":
        """Rescore with ``score(index, score_so_far)`` and keep the best ``k``."""
        def rescore(index: int, current: float, _data: CData) -> float:
            try:
                return current if self._failure else float(score(index, current))
            except BaseException as e:
                self._failure.append(e)
                return current

        callback = ffi.callback("GV_RerankCallback", rescore)
        self._add(lib.GV_PHASE_RERANK_CALLBACK, k, "cannot add the phase", callback={"fn": callback})
        self._keep.append(callback)
        return self

    @_with_db
    def clear_phases(self) -> None:
        lib.gv_pipeline_clear_phases(self._pipe)
        self._keep.clear()

    @property
    def phase_count(self) -> int:
        return lib.gv_pipeline_phase_count(self._pipe)

    @_with_db
    def execute(self, query: Sequence[float], final_k: int = 10) -> list[PhasedResult]:
        """Run every phase and return at most ``final_k`` rows, best first."""
        if final_k <= 0:
            raise ValueError("final_k must be positive")
        if self.phase_count == 0:
            raise ValueError("the pipeline has no phases; start with add_ann")
        if len(query) != self._db.dimension:
            raise ValueError(f"expected {self._db.dimension} dimensions, got {len(query)}")
        results = ffi.new("GV_PhasedResult[]", final_k)
        self._failure.clear()
        lib.gv_last_error_clear()
        n = lib.gv_pipeline_execute(self._pipe, _as_float_buffer(query), len(query), final_k, results)
        if self._failure:
            raise self._failure[0]
        if n < 0:
            raise GigaVectorError(_reason("Pipeline execution failed"))
        return [PhasedResult(results[i].index, results[i].score, results[i].phase_reached) for i in range(n)]

    def get_stats(self) -> PipelineStats:
        """Counts and latency of the last execution."""
        stats = ffi.new("GV_PipelineStats *")
        if lib.gv_pipeline_get_stats(self._pipe, stats) != 0:
            return PipelineStats(0, 0.0)
        try:
            n = stats.phase_count
            return PipelineStats(n, stats.total_latency_ms, *(ffi.unpack(p, n) if n and p != ffi.NULL else []
                                 for p in (stats.phase_input_counts, stats.phase_output_counts,
                                           stats.phase_latencies_ms)))
        finally:
            lib.gv_pipeline_free_stats(stats)


@dataclass(frozen=True)
class LearnedSparseConfig:
    vocab_size: int = 30000
    max_nonzeros: int = 128
    use_wand: bool = True
    wand_block_size: int = 64


@dataclass(frozen=True)
class LearnedSparseEntry:
    token_id: int
    weight: float


@dataclass(frozen=True)
class LearnedSparseResult:
    doc_index: int
    score: float


@dataclass(frozen=True)
class LearnedSparseStats:
    doc_count: int
    total_postings: int
    avg_doc_length: float
    vocab_used: int


class LearnedSparseIndex(_AutoClose):
    def __init__(self, config: Optional[LearnedSparseConfig] = None):
        c_cfg = ffi.new("GV_LearnedSparseConfig *")
        lib.gv_ls_config_init(c_cfg)
        if config:
            c_cfg.vocab_size = config.vocab_size
            c_cfg.max_nonzeros = config.max_nonzeros
            c_cfg.use_wand = 1 if config.use_wand else 0
            c_cfg.wand_block_size = config.wand_block_size
        self._idx = lib.gv_ls_create(c_cfg)
        if self._idx == ffi.NULL:
            raise RuntimeError("Failed to create learned sparse index")

    def close(self) -> None:
        if self._idx != ffi.NULL:
            lib.gv_ls_destroy(self._idx)
            self._idx = ffi.NULL

    def insert(self, entries: Sequence[LearnedSparseEntry]) -> int:
        c_entries = ffi.new("GV_SparseEntry[]", len(entries))
        for i, e in enumerate(entries):
            c_entries[i].index = e.token_id
            c_entries[i].value = e.weight
        return lib.gv_ls_insert(self._idx, c_entries, len(entries))

    def delete(self, doc_id: int) -> None:
        lib.gv_ls_delete(self._idx, doc_id)

    def search(self, query: Sequence[LearnedSparseEntry], k: int = 10) -> list[LearnedSparseResult]:
        c_q = ffi.new("GV_SparseEntry[]", len(query))
        for i, e in enumerate(query):
            c_q[i].index = e.token_id
            c_q[i].value = e.weight
        results = ffi.new("GV_LearnedSparseResult[]", k)
        rc = lib.gv_ls_search(self._idx, c_q, len(query), k, results)
        if rc < 0:
            raise RuntimeError("Learned sparse search failed")
        return [LearnedSparseResult(results[i].doc_index, results[i].score) for i in range(rc)]

    def search_with_threshold(self, query: Sequence[LearnedSparseEntry], min_score: float, k: int = 10) -> list[LearnedSparseResult]:
        c_q = ffi.new("GV_SparseEntry[]", len(query))
        for i, e in enumerate(query):
            c_q[i].index = e.token_id
            c_q[i].value = e.weight
        results = ffi.new("GV_LearnedSparseResult[]", k)
        rc = lib.gv_ls_search_with_threshold(self._idx, c_q, len(query), min_score, k, results)
        if rc < 0:
            raise RuntimeError("Learned sparse threshold search failed")
        return [LearnedSparseResult(results[i].doc_index, results[i].score) for i in range(rc)]

    def get_stats(self) -> LearnedSparseStats:
        stats = ffi.new("GV_LearnedSparseStats *")
        if lib.gv_ls_get_stats(self._idx, stats) != 0:
            return LearnedSparseStats(0, 0, 0.0, 0)
        return LearnedSparseStats(stats.doc_count, stats.total_postings, stats.avg_doc_length, stats.vocab_used)

    @property
    def count(self) -> int:
        return lib.gv_ls_count(self._idx)

    def save(self, path: str) -> None:
        if lib.gv_ls_save(self._idx, path.encode()) != 0:
            raise RuntimeError("Failed to save learned sparse index")

    @classmethod
    def load(cls, path: str) -> "LearnedSparseIndex":
        idx = lib.gv_ls_load(path.encode())
        if idx == ffi.NULL:
            raise RuntimeError("Failed to load learned sparse index")
        obj = cls.__new__(cls)
        obj._idx = idx
        return obj


@dataclass
class GraphDBConfig:
    node_bucket_count: int = 4096
    edge_bucket_count: int = 8192
    enforce_referential_integrity: bool = True


class GraphDB(GraphAlgorithms):
    """Property graph database with traversal and analytics."""

    def __init__(self, config: Optional[GraphDBConfig] = None):
        c_cfg = ffi.new("GV_GraphDBConfig *")
        lib.gv_graph_config_init(c_cfg)
        if config:
            c_cfg.node_bucket_count = config.node_bucket_count
            c_cfg.edge_bucket_count = config.edge_bucket_count
            c_cfg.enforce_referential_integrity = 1 if config.enforce_referential_integrity else 0
        self._g = lib.gv_graph_create(c_cfg)
        if self._g == ffi.NULL:
            raise RuntimeError("Failed to create graph database")

    def __del__(self) -> None:
        if hasattr(self, "_g") and self._g != ffi.NULL:
            lib.gv_graph_destroy(self._g)

    @staticmethod
    def _take_text(ptr) -> Optional[str]:
        """Decode and free a string the library allocated for us; None for NULL."""
        if ptr == ffi.NULL:
            return None
        try:
            return ffi.string(ptr).decode()
        finally:
            lib.gv_free(ptr)

    def add_node(self, label: str) -> int:
        nid = lib.gv_graph_add_node(self._g, label.encode())
        if nid == 0:
            raise RuntimeError("Failed to add node")
        return nid

    def remove_node(self, node_id: int) -> None:
        if lib.gv_graph_remove_node(self._g, node_id) != 0:
            raise RuntimeError(f"Failed to remove node {node_id}")

    def get_node_label(self, node_id: int) -> Optional[str]:
        return self._take_text(lib.gv_graph_copy_node_label(self._g, node_id))

    def set_node_prop(self, node_id: int, key: str, value: str) -> None:
        if lib.gv_graph_set_node_prop(self._g, node_id, key.encode(), value.encode()) != 0:
            raise RuntimeError(f"Failed to set node property {key}")

    def get_node_prop(self, node_id: int, key: str) -> Optional[str]:
        return self._take_text(lib.gv_graph_copy_node_prop(self._g, node_id, key.encode()))

    def find_nodes_by_label(self, label: str, max_count: int = 1024) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_graph_find_nodes_by_label(self._g, label.encode(), out, max_count)
        if n < 0:
            raise RuntimeError("Failed to find nodes by label")
        return [out[i] for i in range(n)]

    def add_edge(self, source: int, target: int, label: str, weight: float = 1.0) -> int:
        eid = lib.gv_graph_add_edge(self._g, source, target, label.encode(), weight)
        if eid == 0:
            raise RuntimeError("Failed to add edge")
        return eid

    def remove_edge(self, edge_id: int) -> None:
        if lib.gv_graph_remove_edge(self._g, edge_id) != 0:
            raise RuntimeError(f"Failed to remove edge {edge_id}")

    def get_edge(self, edge_id: int):
        ends = ffi.new("uint64_t[2]")
        weight = ffi.new("float *")
        label = ffi.new("char **")
        if lib.gv_graph_copy_edge(self._g, edge_id, ends, ends + 1, weight, label) != 0:
            return None
        return {
            "edge_id": edge_id,
            "source_id": ends[0],
            "target_id": ends[1],
            "label": self._take_text(label[0]),
            "weight": weight[0],
        }

    def set_edge_prop(self, edge_id: int, key: str, value: str) -> None:
        if lib.gv_graph_set_edge_prop(self._g, edge_id, key.encode(), value.encode()) != 0:
            raise RuntimeError(f"Failed to set edge property {key}")

    def get_edge_prop(self, edge_id: int, key: str) -> Optional[str]:
        return self._take_text(lib.gv_graph_copy_edge_prop(self._g, edge_id, key.encode()))

    def get_edges_out(self, node_id: int, max_count: int = 1024) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_graph_get_edges_out(self._g, node_id, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to get outgoing edges")
        return [out[i] for i in range(n)]

    def get_edges_in(self, node_id: int, max_count: int = 1024) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_graph_get_edges_in(self._g, node_id, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to get incoming edges")
        return [out[i] for i in range(n)]

    def get_neighbors(self, node_id: int, max_count: int = 1024) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_graph_get_neighbors(self._g, node_id, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to get neighbors")
        return [out[i] for i in range(n)]

    def all_node_ids(self, max_count: int = 4096) -> List[int]:
        """IDs of every node in the graph, up to @p max_count."""
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_graph_get_all_node_ids(self._g, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to list nodes")
        return [out[i] for i in range(n)]

    def bfs(self, start: int, max_depth: int = 10, max_count: int = 4096) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_graph_bfs(self._g, start, max_depth, out, max_count)
        if n < 0:
            raise RuntimeError("BFS failed")
        return [out[i] for i in range(n)]

    def dfs(self, start: int, max_depth: int = 10, max_count: int = 4096) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_graph_dfs(self._g, start, max_depth, out, max_count)
        if n < 0:
            raise RuntimeError("DFS failed")
        return [out[i] for i in range(n)]

    def shortest_path(self, from_id: int, to_id: int) -> Optional[GraphPath]:
        path = ffi.new("GV_GraphPath *")
        rc = lib.gv_graph_shortest_path(self._g, from_id, to_id, path)
        if rc != 0:
            return None
        return _take_path(path)

    def all_paths(self, from_id: int, to_id: int, max_depth: int = 10,
                  max_paths: int = 64) -> List[GraphPath]:
        paths = ffi.new("GV_GraphPath[]", max_paths)
        n = lib.gv_graph_all_paths(self._g, from_id, to_id, max_depth, paths, max_paths)
        if n < 0:
            raise RuntimeError("all_paths failed")
        return [_take_path(paths + i) for i in range(n)]

    def pagerank(self, node_id: int, iterations: int = 20, damping: float = 0.85) -> float:
        return lib.gv_graph_pagerank(self._g, node_id, iterations, damping)

    def degree(self, node_id: int) -> int:
        return lib.gv_graph_degree(self._g, node_id)

    def in_degree(self, node_id: int) -> int:
        return lib.gv_graph_in_degree(self._g, node_id)

    def out_degree(self, node_id: int) -> int:
        return lib.gv_graph_out_degree(self._g, node_id)

    def connected_components(self) -> int:
        n = self.node_count
        if n == 0:
            return 0
        out = ffi.new("uint64_t[]", n)
        rc = lib.gv_graph_connected_components(self._g, out, n)
        if rc < 0:
            raise RuntimeError("Failed to compute connected components")
        return rc

    def clustering_coefficient(self, node_id: int) -> float:
        return lib.gv_graph_clustering_coefficient(self._g, node_id)

    @property
    def node_count(self) -> int:
        return lib.gv_graph_node_count(self._g)

    @property
    def edge_count(self) -> int:
        return lib.gv_graph_edge_count(self._g)

    def save(self, path: str) -> None:
        if lib.gv_graph_save(self._g, path.encode()) != 0:
            raise RuntimeError("Failed to save graph")

    @property
    def version(self) -> int:
        """Mutation counter; bumps on every committed change."""
        return lib.gv_graph_version(self._g)

    def wal_attach(self, snapshot_path: str) -> None:
        """Enable fsync'd write-ahead logging against a snapshot path."""
        if lib.gv_graph_wal_attach(self._g, snapshot_path.encode()) != 0:
            raise RuntimeError("Failed to attach graph WAL")

    def wal_checkpoint(self) -> None:
        """Truncate and fsync the attached WAL."""
        if lib.gv_graph_wal_checkpoint(self._g) != 0:
            raise RuntimeError("Failed to checkpoint graph WAL")

    @classmethod
    def load(cls, path: str) -> "GraphDB":
        g = lib.gv_graph_load(path.encode())
        if g == ffi.NULL:
            raise RuntimeError("Failed to load graph")
        obj = cls.__new__(cls)
        obj._g = g
        return obj


@dataclass
class KGConfig:
    entity_bucket_count: int = 4096
    relation_bucket_count: int = 8192
    embedding_dimension: int = 128
    similarity_threshold: float = 0.7
    link_prediction_threshold: float = 0.8
    max_entities: int = 1000000


@dataclass
class KGSearchResult:
    entity_id: int
    name: str
    type: str
    similarity: float


@dataclass
class KGTriple:
    subject_id: int
    subject_name: str
    predicate: str
    object_id: int
    object_name: str
    score: float


@dataclass
class KGLinkPrediction:
    entity_a: int
    entity_b: int
    predicted_predicate: str
    confidence: float


@dataclass
class KGSubgraph:
    entity_ids: List[int]
    relation_ids: List[int]


@dataclass
class KGStats:
    entity_count: int
    relation_count: int
    triple_count: int
    type_count: int
    predicate_count: int
    embedding_count: int


class CypherError(GigaVectorError):
    """A Cypher statement that does not parse or cannot run."""

    retryable = False


@dataclass(frozen=True)
class CypherResult:
    """Rows of a Cypher statement, every value as text or None; iterate for one dict per row."""

    columns: list[str]
    rows: list[tuple[Optional[str], ...]]
    nodes_created: int
    relationships_created: int

    def __iter__(self) -> Iterator[dict[str, Optional[str]]]:
        return (dict(zip(self.columns, row)) for row in self.rows)

    def __len__(self) -> int:
        return len(self.rows)


def _take_kg_results(out: CData, n: int) -> List[KGSearchResult]:
    """Copy C search results and free them."""
    results = [KGSearchResult(entity_id=r.entity_id, name=_str(r.name), type=_str(r.type), similarity=r.similarity)
               for r in (out[i] for i in range(n))]
    lib.gv_kg_free_search_results(out, n)
    return results


class KnowledgeGraph:
    """Knowledge graph with entities, relations, triples, embeddings, and analytics."""

    def __init__(self, config: Optional[KGConfig] = None, retry_policy: Optional[RetryPolicy] = None):
        c_cfg = ffi.new("GV_KGConfig *")
        lib.gv_kg_config_init(c_cfg)
        if config:
            c_cfg.entity_bucket_count = config.entity_bucket_count
            c_cfg.relation_bucket_count = config.relation_bucket_count
            c_cfg.embedding_dimension = config.embedding_dimension
            c_cfg.similarity_threshold = config.similarity_threshold
            c_cfg.link_prediction_threshold = config.link_prediction_threshold
            c_cfg.max_entities = config.max_entities
        self._closed = True
        self._kg = lib.gv_kg_create(c_cfg)
        if self._kg == ffi.NULL:
            raise RuntimeError("Failed to create knowledge graph")
        self._retry_policy = retry_policy if retry_policy is not None else GRAPH_RETRY
        self._closed = False

    def close(self) -> None:
        """Release the knowledge graph handle."""
        if not self._closed and self._kg != ffi.NULL:
            _close_dependents(self)
            lib.gv_kg_destroy(self._kg)
            self._kg = ffi.NULL
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def add_entity(self, name: str, type_: str, embedding: Optional[List[float]] = None) -> int:
        return call_with_retry(
            lambda: self._add_entity_once(name, type_, embedding),
            self._retry_policy,
            operation="kg_add_entity",
        )

    @property
    def graph(self) -> GraphView:
        """Graph algorithms over this knowledge graph: entity ids are node ids, relation ids edge ids."""
        return GraphView(self)

    def cypher(self, query: str, **parameters: Any) -> CypherResult:
        """Run a Cypher statement.

        Args:
            query: Entities are nodes labelled by their type; relations are edges typed by their predicate.
            parameters: Values for ``$name`` in the query, passed as text and compared as numbers where both
                sides are numeric.

        Raises:
            CypherError: The statement does not parse or cannot run.
        """
        if self._closed:
            raise RuntimeError("knowledge graph is closed")
        engine = lib.gv_cypher_create(self._kg)
        if engine == ffi.NULL:
            raise MemoryError("Failed to create the Cypher engine")
        try:
            keep: list[Any] = []
            for name, value in parameters.items():
                if value is None:
                    raise TypeError(f"parameter {name!r} is None; use IS NULL in the query")
                if lib.gv_cypher_set_parameter(engine, _cstr(name, keep), _cstr(_metadata_value(value), keep)) != 0:
                    raise MemoryError("Failed to set a Cypher parameter")
            out = ffi.new("GV_CypherResult *")
            if lib.gv_cypher_execute(engine, _cstr(query, keep), out) != 0:
                raise CypherError(ffi.string(lib.gv_cypher_last_error(engine)).decode("utf-8", "replace"))
            try:
                width = out.column_count
                cells = [None if c == ffi.NULL else ffi.string(c).decode("utf-8", "replace")
                         for c in out.column_values[0:out.row_count * width]] if out.row_count and width else []
                return CypherResult(
                    columns=[ffi.string(out.column_names[i]).decode() for i in range(width)],
                    rows=[tuple(cells[i:i + width]) for i in range(0, len(cells), width)] if width else [],
                    nodes_created=out.nodes_created, relationships_created=out.relationships_created)
            finally:
                lib.gv_cypher_free_result(out)
        finally:
            lib.gv_cypher_destroy(engine)

    def _add_entity_once(self, name: str, type_: str, embedding: Optional[List[float]] = None) -> int:
        if embedding:
            c_emb = ffi.new("float[]", embedding)
            eid = lib.gv_kg_add_entity(self._kg, name.encode(), type_.encode(), c_emb, len(embedding))
        else:
            eid = lib.gv_kg_add_entity(self._kg, name.encode(), type_.encode(), ffi.NULL, 0)
        if eid == 0:
            raise RuntimeError("Failed to add entity")
        return eid

    def remove_entity(self, entity_id: int) -> None:
        if lib.gv_kg_remove_entity(self._kg, entity_id) != 0:
            raise RuntimeError(f"Failed to remove entity {entity_id}")

    def get_entity(self, entity_id: int):
        e = ffi.new("GV_KGEntity *")
        if lib.gv_kg_get_entity_copy(self._kg, entity_id, e) != 0:
            return None
        try:
            return {
                "entity_id": e.entity_id,
                "name": _str(e.name),
                "type": _str(e.type),
                "dimension": e.dimension,
                "confidence": e.confidence,
            }
        finally:
            lib.gv_kg_entity_free_copy(e)

    def set_entity_prop(self, entity_id: int, key: str, value: str) -> None:
        if lib.gv_kg_set_entity_prop(self._kg, entity_id, key.encode(), value.encode()) != 0:
            raise RuntimeError(f"Failed to set entity property {key}")

    def get_entity_prop(self, entity_id: int, key: str) -> Optional[str]:
        val = lib.gv_kg_get_entity_prop_copy(self._kg, entity_id, key.encode())
        if val == ffi.NULL:
            return None
        try:
            return ffi.string(val).decode()
        finally:
            lib.gv_free(val)

    def find_entities_by_type(self, type_: str, max_count: int = 1024) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_kg_find_entities_by_type(self._kg, type_.encode(), out, max_count)
        if n < 0:
            raise RuntimeError("Failed to find entities by type")
        return [out[i] for i in range(n)]

    def find_entities_by_name(self, name: str, max_count: int = 1024) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_kg_find_entities_by_name(self._kg, name.encode(), out, max_count)
        if n < 0:
            raise RuntimeError("Failed to find entities by name")
        return [out[i] for i in range(n)]

    def add_relation(self, subject: int, predicate: str, object_: int, weight: float = 1.0) -> int:
        return call_with_retry(
            lambda: self._add_relation_once(subject, predicate, object_, weight),
            self._retry_policy,
            operation="kg_add_relation",
        )

    def _add_relation_once(self, subject: int, predicate: str, object_: int, weight: float = 1.0) -> int:
        rid = lib.gv_kg_add_relation(self._kg, subject, predicate.encode(), object_, weight)
        if rid == 0:
            raise RuntimeError("Failed to add relation")
        return rid

    def remove_relation(self, relation_id: int) -> None:
        if lib.gv_kg_remove_relation(self._kg, relation_id) != 0:
            raise RuntimeError(f"Failed to remove relation {relation_id}")

    def add_relation_with_chunk(self, subject: int, predicate: str, object_: int,
                                weight: float = 1.0, chunk_id: str = "") -> int:
        rid = lib.gv_kg_add_relation_with_chunk(
            self._kg, subject, predicate.encode(), object_, weight, chunk_id.encode())
        if rid == 0:
            raise RuntimeError("Failed to add relation")
        return rid

    def query_triples_by_chunk(self, chunk_id: str, max_count: int = 1024) -> List[KGTriple]:
        out = ffi.new("GV_KGTriple[]", max_count)
        n = lib.gv_kg_query_triples_by_chunk(self._kg, chunk_id.encode(), out, max_count)
        if n < 0:
            raise RuntimeError("Failed to query triples by chunk")
        triples = [
            KGTriple(
                subject_id=out[i].subject_id,
                subject_name=_str(out[i].subject_name),
                predicate=_str(out[i].predicate),
                object_id=out[i].object_id,
                object_name=_str(out[i].object_name),
                score=out[i].score,
            )
            for i in range(n)
        ]
        lib.gv_kg_free_triples(out, n)
        return triples

    def remove_relations_by_chunk(self, chunk_id: str) -> int:
        n = lib.gv_kg_remove_relations_by_chunk(self._kg, chunk_id.encode())
        if n < 0:
            raise RuntimeError("Failed to remove relations by chunk")
        return n

    def wal_attach(self, snapshot_path: str) -> None:
        """Enable fsync'd write-ahead logging against a snapshot path."""
        if lib.gv_kg_wal_attach(self._kg, snapshot_path.encode()) != 0:
            raise RuntimeError("Failed to attach KG WAL")

    def wal_checkpoint(self) -> None:
        """Truncate and fsync the attached WAL."""
        if lib.gv_kg_wal_checkpoint(self._kg) != 0:
            raise RuntimeError("Failed to checkpoint KG WAL")

    def expand_context(self, seeds: List[int], radius: int,
                       max_count: int = 1024) -> List[KGTriple]:
        """Multi-hop expansion: triples within `radius` hops of any seed."""
        seeds_arr = ffi.new("uint64_t[]", seeds)
        out = ffi.new("GV_KGTriple[]", max_count)
        n = lib.gv_kg_expand_context(self._kg, seeds_arr, len(seeds),
                                     radius, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to expand context")
        triples = [
            KGTriple(
                subject_id=out[i].subject_id,
                subject_name=_str(out[i].subject_name),
                predicate=_str(out[i].predicate),
                object_id=out[i].object_id,
                object_name=_str(out[i].object_name),
                score=out[i].score,
            )
            for i in range(n)
        ]
        lib.gv_kg_free_triples(out, n)
        return triples

    def remove_entity_prop(self, entity_id: int, key: str) -> None:
        if lib.gv_kg_remove_entity_prop(self._kg, entity_id, key.encode()) != 0:
            raise RuntimeError(f"Failed to remove entity property {key}")

    def remove_relation_prop(self, relation_id: int, key: str) -> None:
        if lib.gv_kg_remove_relation_prop(self._kg, relation_id, key.encode()) != 0:
            raise RuntimeError(f"Failed to remove relation property {key}")

    def get_relation(self, relation_id: int):
        r = ffi.new("GV_KGRelation *")
        if lib.gv_kg_get_relation_copy(self._kg, relation_id, r) != 0:
            return None
        try:
            return {
                "relation_id": r.relation_id,
                "subject_id": r.subject_id,
                "object_id": r.object_id,
                "predicate": _str(r.predicate),
                "weight": r.weight,
            }
        finally:
            lib.gv_kg_relation_free_copy(r)

    def set_relation_prop(self, relation_id: int, key: str, value: str) -> None:
        if lib.gv_kg_set_relation_prop(self._kg, relation_id, key.encode(), value.encode()) != 0:
            raise RuntimeError(f"Failed to set relation property {key}")

    def query_triples(self, subject: Optional[int] = None, predicate: Optional[str] = None,
                      object_: Optional[int] = None, max_count: int = 1024) -> List[KGTriple]:
        c_subj = ffi.new("uint64_t *", subject) if subject is not None else ffi.NULL
        c_pred = predicate.encode() if predicate else ffi.NULL
        c_obj = ffi.new("uint64_t *", object_) if object_ is not None else ffi.NULL
        out = ffi.new("GV_KGTriple[]", max_count)
        n = lib.gv_kg_query_triples(self._kg, c_subj, c_pred, c_obj, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to query triples")
        results = []
        for i in range(n):
            t = out[i]
            results.append(KGTriple(
                subject_id=t.subject_id,
                subject_name=_str(t.subject_name),
                predicate=_str(t.predicate),
                object_id=t.object_id,
                object_name=_str(t.object_name),
                score=t.score,
            ))
        lib.gv_kg_free_triples(out, n)
        return results

    def search_similar(self, query_embedding: List[float], k: int = 10) -> List[KGSearchResult]:
        c_emb = ffi.new("float[]", query_embedding)
        out = ffi.new("GV_KGSearchResult[]", k)
        n = lib.gv_kg_search_similar(self._kg, c_emb, len(query_embedding), k, out)
        if n < 0:
            raise RuntimeError("Failed to search similar entities")
        return _take_kg_results(out, n)

    def search_by_text(self, text: str, query_embedding: Optional[List[float]] = None,
                       k: int = 10) -> List[KGSearchResult]:
        if query_embedding:
            c_emb = ffi.new("float[]", query_embedding)
            emb_ptr = c_emb
            dim = len(query_embedding)
        else:
            emb_ptr = ffi.NULL
            dim = 0
        out = ffi.new("GV_KGSearchResult[]", k)
        n = lib.gv_kg_search_by_text(self._kg, text.encode(), emb_ptr, dim, k, out)
        if n < 0:
            raise RuntimeError("Failed to search by text")
        return _take_kg_results(out, n)

    def hybrid_search(self, query_embedding: List[float], entity_type: Optional[str] = None,
                      predicate_filter: Optional[str] = None, k: int = 10) -> List[KGSearchResult]:
        c_emb = ffi.new("float[]", query_embedding)
        c_type = entity_type.encode() if entity_type else ffi.NULL
        c_pred = predicate_filter.encode() if predicate_filter else ffi.NULL
        out = ffi.new("GV_KGSearchResult[]", k)
        n = lib.gv_kg_hybrid_search(self._kg, c_emb, len(query_embedding), c_type, c_pred, k, out)
        if n < 0:
            raise RuntimeError("Failed to perform hybrid search")
        return _take_kg_results(out, n)

    def resolve_entity(self, name: str, type_: str, embedding: Optional[List[float]] = None) -> int:
        if embedding:
            c_emb = ffi.new("float[]", embedding)
            eid = lib.gv_kg_resolve_entity(self._kg, name.encode(), type_.encode(), c_emb, len(embedding))
        else:
            eid = lib.gv_kg_resolve_entity(self._kg, name.encode(), type_.encode(), ffi.NULL, 0)
        if eid == 0:
            raise RuntimeError("Failed to resolve entity")
        return eid

    def find_duplicates(self, threshold: float = 0.9, max_count: int = 256) -> List[KGLinkPrediction]:
        out = ffi.new("GV_KGLinkPrediction[]", max_count)
        n = lib.gv_kg_find_duplicates(self._kg, threshold, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to find duplicates")
        results = []
        for i in range(n):
            p = out[i]
            results.append(KGLinkPrediction(
                entity_a=p.entity_a, entity_b=p.entity_b,
                predicted_predicate=_str(p.predicted_predicate),
                confidence=p.confidence,
            ))
        return results

    def merge_entities(self, keep_id: int, merge_id: int) -> None:
        if lib.gv_kg_merge_entities(self._kg, keep_id, merge_id) != 0:
            raise RuntimeError("Failed to merge entities")

    def predict_links(self, entity_id: int, k: int = 10) -> List[KGLinkPrediction]:
        out = ffi.new("GV_KGLinkPrediction[]", k)
        n = lib.gv_kg_predict_links(self._kg, entity_id, k, out)
        if n < 0:
            raise RuntimeError("Failed to predict links")
        results = []
        for i in range(n):
            p = out[i]
            results.append(KGLinkPrediction(
                entity_a=p.entity_a, entity_b=p.entity_b,
                predicted_predicate=_str(p.predicted_predicate),
                confidence=p.confidence,
            ))
        return results

    def get_neighbors(self, entity_id: int, max_count: int = 1024) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_kg_get_neighbors(self._kg, entity_id, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to get neighbors")
        return [out[i] for i in range(n)]

    def traverse(self, start: int, max_depth: int = 3, max_count: int = 4096) -> List[int]:
        out = ffi.new("uint64_t[]", max_count)
        n = lib.gv_kg_traverse(self._kg, start, max_depth, out, max_count)
        if n < 0:
            raise RuntimeError("Traversal failed")
        return [out[i] for i in range(n)]

    def shortest_path(self, from_id: int, to_id: int, max_len: int = 256) -> Optional[List[int]]:
        out = ffi.new("uint64_t[]", max_len)
        n = lib.gv_kg_shortest_path(self._kg, from_id, to_id, out, max_len)
        if n < 0:
            return None
        return [out[i] for i in range(n)]

    def extract_subgraph(self, center: int, radius: int = 2) -> KGSubgraph:
        sg = ffi.new("GV_KGSubgraph *")
        if lib.gv_kg_extract_subgraph(self._kg, center, radius, sg) != 0:
            raise RuntimeError("Failed to extract subgraph")
        result = KGSubgraph(
            entity_ids=[sg.entity_ids[i] for i in range(sg.entity_count)],
            relation_ids=[sg.relation_ids[i] for i in range(sg.relation_count)],
        )
        lib.gv_kg_free_subgraph(sg)
        return result

    def get_stats(self) -> KGStats:
        stats = ffi.new("GV_KGStats *")
        if lib.gv_kg_get_stats(self._kg, stats) != 0:
            raise RuntimeError("Failed to get KG stats")
        return KGStats(
            entity_count=stats.entity_count,
            relation_count=stats.relation_count,
            triple_count=stats.triple_count,
            type_count=stats.type_count,
            predicate_count=stats.predicate_count,
            embedding_count=stats.embedding_count,
        )

    def entity_centrality(self, entity_id: int) -> float:
        return lib.gv_kg_entity_centrality(self._kg, entity_id)

    def get_entity_types(self, max_count: int = 256) -> List[str]:
        out = ffi.new("char *[]", max_count)
        n = lib.gv_kg_get_entity_types(self._kg, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to get entity types")
        types = []
        for i in range(n):
            if out[i] != ffi.NULL:
                types.append(ffi.string(out[i]).decode())
                lib.gv_free(out[i])
        return types

    def get_predicates(self, max_count: int = 256) -> List[str]:
        out = ffi.new("char *[]", max_count)
        n = lib.gv_kg_get_predicates(self._kg, out, max_count)
        if n < 0:
            raise RuntimeError("Failed to get predicates")
        predicates = []
        for i in range(n):
            if out[i] != ffi.NULL:
                predicates.append(ffi.string(out[i]).decode())
                lib.gv_free(out[i])
        return predicates

    def save(self, path: str) -> None:
        if lib.gv_kg_save(self._kg, path.encode()) != 0:
            raise RuntimeError("Failed to save knowledge graph")

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        kg = lib.gv_kg_load(path.encode())
        if kg == ffi.NULL:
            raise RuntimeError("Failed to load knowledge graph")
        obj = cls.__new__(cls)
        obj._kg = kg
        obj._closed = False
        obj._retry_policy = GRAPH_RETRY
        return obj


class FilterExpr:
    """Base class for composable search filter expressions.

    Subclasses override ``to_expr()`` to produce a filter string compatible
    with :meth:`Database.search_with_filter_expr`.

    Expressions can be combined with ``&`` (AND), ``|`` (OR), and ``~`` (NOT).
    """

    def to_expr(self) -> str:
        raise NotImplementedError

    def __and__(self, other: "FilterExpr") -> "FilterExpr":
        return _AndFilter(self, other)

    def __or__(self, other: "FilterExpr") -> "FilterExpr":
        return _OrFilter(self, other)

    def __invert__(self) -> "FilterExpr":
        return _NotFilter(self)

    def __repr__(self) -> str:
        return f"FilterExpr({self.to_expr()!r})"


class _CompareFilter(FilterExpr):
    """Comparison filter: field <op> value."""

    __slots__ = ("_field", "_op", "_value")

    def __init__(self, field: str, op: str, value: Any) -> None:
        self._field = field
        self._op = op
        self._value = value

    def to_expr(self) -> str:
        if isinstance(self._value, str):
            escaped = self._value.replace('"', '\\"')
            return f'{self._field} {self._op} "{escaped}"'
        return f"{self._field} {self._op} {self._value}"


class _StringMatchFilter(FilterExpr):
    """String match filter: CONTAINS or PREFIX."""

    __slots__ = ("_field", "_kind", "_value")

    def __init__(self, field: str, kind: str, value: str) -> None:
        self._field = field
        self._kind = kind
        self._value = value

    def to_expr(self) -> str:
        escaped = self._value.replace('"', '\\"')
        return f'{self._field} {self._kind} "{escaped}"'


class _InFilter(FilterExpr):
    """IN filter: field IN (val1, val2, ...)."""

    __slots__ = ("_field", "_values")

    def __init__(self, field: str, values: Sequence[Any]) -> None:
        self._field = field
        self._values = list(values)

    def to_expr(self) -> str:
        parts = []
        for v in self._values:
            if isinstance(v, str):
                escaped = v.replace('"', '\\"')
                parts.append(f'"{escaped}"')
            else:
                parts.append(str(v))
        return f'{self._field} IN ({", ".join(parts)})'


class _AndFilter(FilterExpr):
    """Logical AND of two filters."""

    __slots__ = ("_left", "_right")

    def __init__(self, left: FilterExpr, right: FilterExpr) -> None:
        self._left = left
        self._right = right

    def to_expr(self) -> str:
        return f"({self._left.to_expr()} AND {self._right.to_expr()})"


class _OrFilter(FilterExpr):
    """Logical OR of two filters."""

    __slots__ = ("_left", "_right")

    def __init__(self, left: FilterExpr, right: FilterExpr) -> None:
        self._left = left
        self._right = right

    def to_expr(self) -> str:
        return f"({self._left.to_expr()} OR {self._right.to_expr()})"


class _NotFilter(FilterExpr):
    """Logical NOT of a filter."""

    __slots__ = ("_inner",)

    def __init__(self, inner: FilterExpr) -> None:
        self._inner = inner

    def to_expr(self) -> str:
        return f"NOT ({self._inner.to_expr()})"


class Field:
    """Fluent filter builder for a metadata field.

    Example::

        f = Field("category")
        expr = (f == "A") & (Field("score") >= 0.5)
        hits = db.search_filtered(query, k=10, filter=expr)
    """

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __eq__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return _CompareFilter(self._name, "==", value)

    def __ne__(self, value: Any) -> FilterExpr:  # type: ignore[override]
        return _CompareFilter(self._name, "!=", value)

    def __gt__(self, value: Any) -> FilterExpr:
        return _CompareFilter(self._name, ">", value)

    def __ge__(self, value: Any) -> FilterExpr:
        return _CompareFilter(self._name, ">=", value)

    def __lt__(self, value: Any) -> FilterExpr:
        return _CompareFilter(self._name, "<", value)

    def __le__(self, value: Any) -> FilterExpr:
        return _CompareFilter(self._name, "<=", value)

    def contains(self, value: str) -> FilterExpr:
        return _StringMatchFilter(self._name, "CONTAINS", value)

    def prefix(self, value: str) -> FilterExpr:
        return _StringMatchFilter(self._name, "PREFIX", value)

    def is_in(self, values: Sequence[Any]) -> FilterExpr:
        return _InFilter(self._name, values)

    def __repr__(self) -> str:
        return f"Field({self._name!r})"


class ScrollIterator:
    """Lazy iterator over all vectors in a database using batched scroll calls.

    Example::

        for entry in db.iter_scroll(batch_size=100):
            print(entry.index, entry.metadata)
    """

    __slots__ = ("_db", "_batch_size", "_offset", "_buffer", "_buf_idx", "_exhausted")

    def __init__(self, db: "Database", batch_size: int = 200) -> None:
        self._db = db
        self._batch_size = batch_size
        self._offset = 0
        self._buffer: list[ScrollEntry] = []
        self._buf_idx = 0
        self._exhausted = False

    def __iter__(self) -> "ScrollIterator":
        return self

    def __next__(self) -> ScrollEntry:
        if self._buf_idx >= len(self._buffer):
            if self._exhausted:
                raise StopIteration
            self._buffer = self._db.scroll(offset=self._offset, limit=self._batch_size)
            self._buf_idx = 0
            if not self._buffer:
                self._exhausted = True
                raise StopIteration
            self._offset += len(self._buffer)
        entry = self._buffer[self._buf_idx]
        self._buf_idx += 1
        return entry


@dataclass
class DiscoveryConfig:
    positive_weight: float = 1.0
    negative_weight: float = 0.5
    distance_type: int = 1
    oversample: int = 2


@dataclass(frozen=True)
class DiscoveryResult:
    """A single discovery search result."""
    index: int
    score: float


class DiscoveryAPI:
    """Discovery / context-based search API.

    Provides discovery search that finds vectors similar to positive examples
    and dissimilar to negative examples, leveraging the C recommend engine.
    """

    @staticmethod
    def discover_by_ids(
        db: Database,
        positive_ids: list[int],
        negative_ids: list[int] | None = None,
        k: int = 10,
        config: DiscoveryConfig | None = None,
    ) -> list[DiscoveryResult]:
        if not positive_ids:
            raise ValueError("positive_ids must not be empty")
        cfg = config or DiscoveryConfig()
        c_cfg = ffi.new("GV_RecommendConfig *")
        lib.gv_recommend_config_init(c_cfg)
        c_cfg.positive_weight = cfg.positive_weight
        c_cfg.negative_weight = cfg.negative_weight
        c_cfg.distance_type = cfg.distance_type
        c_cfg.oversample = cfg.oversample
        c_cfg.exclude_input = 1

        c_pos = ffi.new("size_t[]", positive_ids)
        neg_ids = negative_ids or []
        c_neg = ffi.new("size_t[]", neg_ids) if neg_ids else ffi.NULL
        c_results = ffi.new("GV_RecommendResult[]", k)

        count = lib.gv_recommend_by_id(
            db._db, c_pos, len(positive_ids),
            c_neg, len(neg_ids), k, c_cfg, c_results,
        )
        if count < 0:
            raise RuntimeError("Discovery search failed")
        return [
            DiscoveryResult(index=int(c_results[i].index), score=float(c_results[i].score))
            for i in range(count)
        ]

    @staticmethod
    def discover_by_vectors(
        db: Database,
        target: Sequence[float],
        context: list[tuple[Sequence[float], float]] | None = None,
        k: int = 10,
        config: DiscoveryConfig | None = None,
    ) -> list[DiscoveryResult]:
        """Search near *target* biased by context pairs (vector, weight)."""
        if len(target) != db.dimension:
            raise ValueError(f"target dimension mismatch: expected {db.dimension}")
        cfg = config or DiscoveryConfig()

        dim = db.dimension
        centroid = list(target)
        total_weight = 1.0
        if context:
            for vec, weight in context:
                if len(vec) != dim:
                    raise ValueError(f"context vector dimension mismatch: expected {dim}")
                for d in range(dim):
                    centroid[d] += vec[d] * weight
                total_weight += abs(weight)
        if total_weight > 0:
            centroid = [c / total_weight for c in centroid]

        qbuf = ffi.new("float[]", centroid)
        results = ffi.new("GV_SearchResult[]", k * cfg.oversample)
        n = lib.gv_db_search(db._db, qbuf, k * cfg.oversample, results, cfg.distance_type)
        if n < 0:
            raise RuntimeError("Discovery vector search failed")
        out: list[DiscoveryResult] = []
        for i in range(min(n, k)):
            res = results[i]
            out.append(DiscoveryResult(index=int(res.id), score=float(res.distance)))
        return out


def _get_vectors_batch(self: Database, indices: Sequence[int]) -> dict[int, list[float] | None]:
    result: dict[int, list[float] | None] = {}
    for idx in indices:
        result[idx] = self.get_vector(idx)
    return result


Database.get_vectors_batch = _get_vectors_batch  # type: ignore[attr-defined]


def _search_filtered(
    self: Database,
    query: Sequence[float],
    k: int,
    filter: FilterExpr,
    distance: DistanceType = DistanceType.EUCLIDEAN,
) -> list[SearchHit]:
    return self.search_with_filter_expr(query, k, distance=distance, filter_expr=filter.to_expr())


Database.search_filtered = _search_filtered  # type: ignore[attr-defined]


def _iter_scroll(self: Database, batch_size: int = 200) -> ScrollIterator:
    return ScrollIterator(self, batch_size=batch_size)


Database.iter_scroll = _iter_scroll  # type: ignore[attr-defined]


@dataclass
class CollectionConfig:
    name: str
    dimension: int
    index_type: str = "HNSW"
    max_vectors: int = 0


@dataclass(frozen=True)
class CollectionInfo:
    """Information about an existing collection."""
    name: str
    dimension: int
    index_type: str
    vector_count: int
    memory_bytes: int
    created_at: int
    last_modified: int


class CollectionManager:
    """High-level collection management wrapping NamespaceManager.

    Provides a Qdrant/Milvus-style ``collections`` API on top of GigaVector's
    namespace system.
    """

    def __init__(self, namespace_mgr: NamespaceManager | None = None) -> None:
        self._ns_mgr = namespace_mgr or NamespaceManager()
        self._owns_mgr = namespace_mgr is None

    def close(self) -> None:
        if self._owns_mgr:
            self._ns_mgr.close()

    def create(self, config: CollectionConfig) -> None:
        try:
            idx_type = NSIndexType[config.index_type.upper()]
        except KeyError:
            raise ValueError(f"unknown index type {config.index_type!r}") from None
        ns_config = NamespaceConfig(
            name=config.name,
            dimension=config.dimension,
            index_type=idx_type,
            max_vectors=config.max_vectors,
        )
        self._ns_mgr.create(ns_config).close()

    def get(self, name: str) -> Namespace | None:
        return self._ns_mgr.get(name)

    def delete(self, name: str) -> None:
        self._ns_mgr.delete(name)

    def list(self) -> list[str]:
        return self._ns_mgr.list()

    def exists(self, name: str) -> bool:
        return self._ns_mgr.exists(name)

    def get_info(self, name: str) -> CollectionInfo | None:
        ns = self._ns_mgr.get(name)
        if ns is None:
            return None
        with ns:
            info = ns.get_info()
        return CollectionInfo(
            name=info.name,
            dimension=info.dimension,
            index_type=info.index_type.name if hasattr(info.index_type, "name") else str(info.index_type),
            vector_count=info.vector_count,
            memory_bytes=info.memory_bytes,
            created_at=info.created_at,
            last_modified=info.last_modified,
        )


@dataclass
class TemporalEdge:
    relation_id: int
    subject_id: int
    predicate: str
    object_id: int
    weight: float
    t_commit: float
    t_valid_from: Optional[float] = None
    t_valid_to: Optional[float] = None
    context: str = ""


class TemporalKnowledgeGraph:
    """Append-only temporal wrapper over KnowledgeGraph.

    Edges are never overwritten - each mutation appends a new edge with
    (t_valid_from, t_valid_to) metadata, enabling point-in-time queries
    and full state-transition history.
    """

    def __init__(self, kg: KnowledgeGraph) -> None:
        self._kg = kg
        self._temporal_edges: dict[int, TemporalEdge] = {}
        self._entity_edges: dict[tuple[int, str, int], list[int]] = {}

    @property
    def kg(self) -> KnowledgeGraph:
        return self._kg

    def add_temporal_relation(
        self,
        subject: int,
        predicate: str,
        object_: int,
        weight: float = 1.0,
        t_valid_from: Optional[float] = None,
        t_valid_to: Optional[float] = None,
        context: str = "",
    ) -> int:
        import time
        rid = self._kg.add_relation(subject, predicate, object_, weight)
        edge = TemporalEdge(
            relation_id=rid,
            subject_id=subject,
            predicate=predicate,
            object_id=object_,
            weight=weight,
            t_commit=time.time(),
            t_valid_from=t_valid_from,
            t_valid_to=t_valid_to,
            context=context,
        )
        self._temporal_edges[rid] = edge
        key = (subject, predicate, object_)
        self._entity_edges.setdefault(key, []).append(rid)
        if context:
            self._kg.set_relation_prop(rid, "_ctx", context)
        if t_valid_from is not None:
            self._kg.set_relation_prop(rid, "_t_valid_from", str(t_valid_from))
        if t_valid_to is not None:
            self._kg.set_relation_prop(rid, "_t_valid_to", str(t_valid_to))
        return rid

    def get_edge_history(
        self, subject: int, predicate: str, object_: int
    ) -> list[TemporalEdge]:
        key = (subject, predicate, object_)
        rids = self._entity_edges.get(key, [])
        edges = [self._temporal_edges[r] for r in rids if r in self._temporal_edges]
        edges.sort(key=lambda e: e.t_commit)
        return edges

    def get_current_state(
        self, subject: int, predicate: str, object_: int
    ) -> Optional[TemporalEdge]:
        history = self.get_edge_history(subject, predicate, object_)
        return history[-1] if history else None

    def get_state_at(
        self, subject: int, predicate: str, object_: int, t: float
    ) -> Optional[TemporalEdge]:
        for edge in reversed(self.get_edge_history(subject, predicate, object_)):
            if edge.t_valid_from is not None and t < edge.t_valid_from:
                continue
            if edge.t_valid_to is not None and t > edge.t_valid_to:
                continue
            return edge
        return None

    def query_temporal(
        self,
        subject: Optional[int] = None,
        predicate: Optional[str] = None,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
    ) -> list[TemporalEdge]:
        results: list[TemporalEdge] = []
        for edge in self._temporal_edges.values():
            if subject is not None and edge.subject_id != subject:
                continue
            if predicate is not None and edge.predicate != predicate:
                continue
            if t_min is not None:
                if edge.t_valid_to is not None and edge.t_valid_to < t_min:
                    continue
            if t_max is not None:
                if edge.t_valid_from is not None and edge.t_valid_from > t_max:
                    continue
            results.append(edge)
        results.sort(key=lambda e: e.t_commit)
        return results

    def diff(
        self, subject: int, predicate: str, object_: int
    ) -> list[tuple[TemporalEdge, Optional[TemporalEdge]]]:
        history = self.get_edge_history(subject, predicate, object_)
        return [(edge, history[i - 1] if i > 0 else None)
                for i, edge in enumerate(history)]


@dataclass
class GraphAugmentedHit:
    vector_index: int
    distance: float
    vector: Optional[Vector] = None
    graph_context: Optional[list[KGTriple]] = None
    expanded_entities: Optional[list[dict]] = None
    combined_score: float = 0.0


@dataclass
class GraphSearchConfig:
    expansion_hops: int = 2
    max_graph_results: int = 10
    graph_weight: float = 0.3
    vector_weight: float = 0.7
    expand_entity_types: Optional[list[str]] = None


def search_with_graph_expansion(
    db: Database,
    kg: KnowledgeGraph,
    query: Sequence[float],
    k: int,
    entity_ids: Optional[list[int]] = None,
    config: Optional[GraphSearchConfig] = None,
    distance: DistanceType = DistanceType.COSINE,
) -> list[GraphAugmentedHit]:
    """Vector search with per-hit KG entity expansion and score fusion."""
    cfg = config or GraphSearchConfig()
    hits = db.search(query, k=k * 2, distance=distance)

    results: list[GraphAugmentedHit] = []
    for hit in hits:
        linked_eids: list[int] = []
        eid_str = hit.vector.metadata.get("_entity_ids", "")
        if eid_str:
            linked_eids = [int(x) for x in eid_str.split(",") if x.strip()]
        if entity_ids:
            linked_eids.extend(entity_ids)

        graph_context: list[KGTriple] = []
        expanded: list[dict] = []
        for eid in linked_eids:
            graph_context.extend(kg.query_triples(subject=eid))
            for nid in kg.traverse(eid, max_depth=cfg.expansion_hops,
                                   max_count=cfg.max_graph_results):
                ent = kg.get_entity(nid)
                if ent:
                    if cfg.expand_entity_types and ent.get("type") not in cfg.expand_entity_types:
                        continue
                    expanded.append(ent)

        graph_score = min(len(graph_context) / max(cfg.max_graph_results, 1), 1.0)
        max_dist = max((h.distance for h in hits), default=1.0) or 1.0
        vector_score = 1.0 - (hit.distance / max_dist)
        combined = cfg.vector_weight * vector_score + cfg.graph_weight * graph_score

        results.append(GraphAugmentedHit(
            vector_index=hit.id,
            distance=hit.distance,
            vector=hit.vector,
            graph_context=graph_context or None,
            expanded_entities=expanded or None,
            combined_score=combined,
        ))

    results.sort(key=lambda r: r.combined_score, reverse=True)
    return results[:k]


@dataclass
class RetentionConfig:
    decay_lambda: float = 0.01
    reinforcement_sigma: float = 0.1
    default_salience: float = 1.0
    eviction_threshold: float = 0.1


@dataclass
class RetentionRecord:
    vector_index: int
    salience: float
    created_at: float
    access_times: list[float]


class RetentionScorer:
    """Ebbinghaus-curve retention scoring with access-frequency reinforcement.

    R(t) = salience * e^(-lambda * dt) + sigma * sum(1 / (t - t_access_i))
    """

    def __init__(self, config: Optional[RetentionConfig] = None) -> None:
        self._config = config or RetentionConfig()
        self._records: dict[int, RetentionRecord] = {}

    @property
    def config(self) -> RetentionConfig:
        return self._config

    @property
    def tracked_count(self) -> int:
        return len(self._records)

    def register(self, vector_index: int, salience: Optional[float] = None) -> None:
        import time
        self._records[vector_index] = RetentionRecord(
            vector_index=vector_index,
            salience=salience if salience is not None else self._config.default_salience,
            created_at=time.time(),
            access_times=[],
        )

    def record_access(self, vector_index: int) -> None:
        import time
        rec = self._records.get(vector_index)
        if rec is None:
            self.register(vector_index)
            rec = self._records[vector_index]
        rec.access_times.append(time.time())

    def score(self, vector_index: int, t: Optional[float] = None) -> float:
        import math
        import time
        t = t or time.time()
        rec = self._records.get(vector_index)
        if rec is None:
            return 0.0
        decay = rec.salience * math.exp(-self._config.decay_lambda * (t - rec.created_at))
        reinforcement = sum(1.0 / (t - ta) for ta in rec.access_times if t > ta)
        return decay + self._config.reinforcement_sigma * reinforcement

    def get_eviction_candidates(self, t: Optional[float] = None) -> list[int]:
        return [idx for idx in self._records
                if self.score(idx, t) < self._config.eviction_threshold]

    def bulk_score(self, t: Optional[float] = None) -> list[tuple[int, float]]:
        import time
        t = t or time.time()
        scored = [(idx, self.score(idx, t)) for idx in self._records]
        scored.sort(key=lambda x: x[1])
        return scored

    def set_salience(self, vector_index: int, salience: float) -> None:
        rec = self._records.get(vector_index)
        if rec:
            rec.salience = salience

    def remove(self, vector_index: int) -> None:
        self._records.pop(vector_index, None)


@dataclass
class MemoryStoreConfig:
    content_dimension: int = 128
    context_dimension: int = 128
    content_weight: float = 0.4
    context_weight: float = 0.4
    sparse_weight: float = 0.2
    distance_type: DistanceType = DistanceType.COSINE
    rrf_k: float = 60.0


@dataclass(frozen=True)
class MemoryRecord:
    record_id: int
    content_vector: list[float]
    context_vector: Optional[list[float]] = None
    sparse_terms: Optional[dict[str, float]] = None
    metadata: Optional[dict[str, str]] = None


@dataclass(frozen=True)
class MemorySearchHit:
    record_id: int
    content_score: float
    context_score: float
    sparse_score: float
    combined_score: float
    metadata: Optional[dict[str, str]] = None


class MemoryStore:
    """Stores content + context + sparse per record, fuses via RRF on search."""

    def __init__(self, db: Database, bm25: Optional[BM25Index] = None,
                 config: Optional[MemoryStoreConfig] = None) -> None:
        self._db = db
        self._bm25 = bm25
        self._config = config or MemoryStoreConfig()
        self._context_vectors: dict[int, list[float]] = {}
        self._metadata: dict[int, dict[str, str]] = {}
        self._next_id = 0

    @property
    def config(self) -> MemoryStoreConfig:
        return self._config

    @property
    def count(self) -> int:
        return self._next_id

    def insert(
        self,
        content_vector: Sequence[float],
        context_vector: Optional[Sequence[float]] = None,
        sparse_text: Optional[str] = None,
        metadata: Optional[dict[str, str]] = None,
    ) -> int:
        meta = dict(metadata) if metadata else {}
        record_id = self._next_id
        meta["_memory_id"] = str(record_id)
        self._db.add_vector(list(content_vector), metadata=meta)
        if context_vector is not None:
            self._context_vectors[record_id] = list(context_vector)
        if sparse_text and self._bm25:
            self._bm25.add_document(record_id, sparse_text)
        self._metadata[record_id] = meta
        self._next_id += 1
        return record_id

    def search(
        self,
        query_vector: Sequence[float],
        query_text: Optional[str] = None,
        k: int = 10,
    ) -> list[MemorySearchHit]:
        cfg = self._config
        rrf_k = cfg.rrf_k

        content_hits = self._db.search(query_vector, k=k * 3, distance=cfg.distance_type)
        content_ranks: dict[int, int] = {}
        content_scores: dict[int, float] = {}
        for rank, hit in enumerate(content_hits):
            mid_str = hit.vector.metadata.get("_memory_id", "")
            if mid_str:
                mid = int(mid_str)
                content_ranks[mid] = rank + 1
                content_scores[mid] = hit.distance

        context_ranks: dict[int, int] = {}
        context_scores: dict[int, float] = {}
        if self._context_vectors:
            import math
            q = list(query_vector)
            q_norm = math.sqrt(sum(x * x for x in q)) or 1.0
            scored = []
            for mid, cvec in self._context_vectors.items():
                c_norm = math.sqrt(sum(x * x for x in cvec)) or 1.0
                sim = sum(a * b for a, b in zip(q, cvec)) / (q_norm * c_norm)
                scored.append((mid, 1.0 - sim))
            scored.sort(key=lambda x: x[1])
            for rank, (mid, dist) in enumerate(scored[:k * 3]):
                context_ranks[mid] = rank + 1
                context_scores[mid] = dist

        sparse_ranks: dict[int, int] = {}
        sparse_scores: dict[int, float] = {}
        if query_text and self._bm25:
            for rank, hit in enumerate(self._bm25.search(query_text, k=k * 3)):
                sparse_ranks[hit.doc_id] = rank + 1
                sparse_scores[hit.doc_id] = hit.score

        all_ids = set(content_ranks) | set(context_ranks) | set(sparse_ranks)
        fused: list[MemorySearchHit] = []
        for mid in all_ids:
            cr = content_ranks.get(mid)
            xr = context_ranks.get(mid)
            sr = sparse_ranks.get(mid)
            combined = (
                (cfg.content_weight / (rrf_k + cr) if cr else 0.0) +
                (cfg.context_weight / (rrf_k + xr) if xr else 0.0) +
                (cfg.sparse_weight / (rrf_k + sr) if sr else 0.0)
            )
            fused.append(MemorySearchHit(
                record_id=mid,
                content_score=content_scores.get(mid, 0.0),
                context_score=context_scores.get(mid, 0.0),
                sparse_score=sparse_scores.get(mid, 0.0),
                combined_score=combined,
                metadata=self._metadata.get(mid),
            ))
        fused.sort(key=lambda h: h.combined_score, reverse=True)
        return fused[:k]


@dataclass(frozen=True)
class MultiQueryHit:
    vector_index: int
    distance: float
    rrf_score: float
    source_queries: int
    vector: Optional[Vector] = None


def search_multi_query(
    db: Database,
    queries: list[Sequence[float]],
    k: int = 10,
    distance: DistanceType = DistanceType.COSINE,
    rrf_k: float = 60.0,
) -> list[MultiQueryHit]:
    """Run N query variants, deduplicate results, rank-fuse via RRF."""
    all_ranks: dict[int, list[int]] = {}
    best_distance: dict[int, float] = {}
    best_vector: dict[int, Vector] = {}
    source_count: dict[int, int] = {}

    for _qi, q in enumerate(queries):
        for rank, hit in enumerate(db.search(q, k=k * 2, distance=distance)):
            vid = hit.id
            all_ranks.setdefault(vid, []).append(rank + 1)
            source_count[vid] = source_count.get(vid, 0) + 1
            if vid not in best_distance or hit.distance < best_distance[vid]:
                best_distance[vid] = hit.distance
                best_vector[vid] = hit.vector

    results = [
        MultiQueryHit(
            vector_index=vid,
            distance=best_distance[vid],
            rrf_score=sum(1.0 / (rrf_k + r) for r in ranks),
            source_queries=source_count[vid],
            vector=best_vector.get(vid),
        )
        for vid, ranks in all_ranks.items()
    ]
    results.sort(key=lambda h: h.rrf_score, reverse=True)
    return results[:k]


@dataclass(frozen=True)
class LinkedChunk:
    vector_index: int
    entity_ids: list[int]


@dataclass(frozen=True)
class ExpandedSearchHit:
    vector_index: int
    distance: float
    vector: Optional[Vector] = None
    linked_entities: Optional[list[dict]] = None
    related_triples: Optional[list[KGTriple]] = None


class EntityLinker:
    """Links vector chunks to KG entities at insert time; expands them on search."""

    def __init__(self, db: Database, kg: KnowledgeGraph) -> None:
        self._db = db
        self._kg = kg
        self._links: dict[int, list[int]] = {}

    @property
    def link_count(self) -> int:
        return len(self._links)

    def insert_linked(
        self,
        vector: Sequence[float],
        entity_ids: list[int],
        metadata: Optional[dict[str, str]] = None,
    ) -> int:
        meta = dict(metadata) if metadata else {}
        meta["_entity_ids"] = ",".join(str(e) for e in entity_ids)
        self._db.add_vector(list(vector), metadata=meta)
        cnt = self._db.count
        vid = cnt() - 1 if callable(cnt) else cnt - 1
        self._links[vid] = list(entity_ids)
        return vid

    def link(self, vector_index: int, entity_ids: list[int]) -> None:
        self._links[vector_index] = list(entity_ids)

    def get_links(self, vector_index: int) -> list[int]:
        return self._links.get(vector_index, [])

    def search_and_expand(
        self,
        query: Sequence[float],
        k: int = 10,
        expansion_depth: int = 1,
        max_triples: int = 20,
        distance: DistanceType = DistanceType.COSINE,
    ) -> list[ExpandedSearchHit]:
        hits = self._db.search(query, k=k, distance=distance)
        results: list[ExpandedSearchHit] = []
        for hit in hits:
            eids: list[int] = []
            eid_str = hit.vector.metadata.get("_entity_ids", "")
            if eid_str:
                eids = [int(x) for x in eid_str.split(",") if x.strip()]
            if not eids:
                eids = self._links.get(hit.id, [])

            entities: list[dict] = []
            triples: list[KGTriple] = []
            for eid in eids:
                ent = self._kg.get_entity(eid)
                if ent:
                    entities.append(ent)
                triples.extend(self._kg.query_triples(subject=eid, max_count=max_triples))
                if expansion_depth > 1:
                    for nid in self._kg.traverse(eid, max_depth=expansion_depth, max_count=50):
                        if nid != eid:
                            triples.extend(self._kg.query_triples(subject=nid, max_count=5))

            seen: set[tuple] = set()
            unique_triples: list[KGTriple] = []
            for tr in triples:
                key = (tr.subject_id, tr.predicate, tr.object_id)
                if key not in seen:
                    seen.add(key)
                    unique_triples.append(tr)

            results.append(ExpandedSearchHit(
                vector_index=hit.id,
                distance=hit.distance,
                vector=hit.vector,
                linked_entities=entities or None,
                related_triples=unique_triples[:max_triples] or None,
            ))
        return results


@dataclass(frozen=True)
class PostingCacheStats:
    cache_hits: int
    cache_misses: int
    cached_segments: int
    cache_capacity: int


class PostingPayloadType(IntEnum):
    FLOAT = 0
    SQ8 = 1
    PQ = 2


@dataclass(frozen=True)
class PostingVector:
    vector_id: int
    version: int
    data: list[float]


class PostingCatalog(_Closeable):
    """On-disk append-only posting list catalog for larger-than-RAM partitions."""

    def __init__(self, base_dir: str, sector_size: int = 4096) -> None:
        self._keepalive: list = []
        self._cat = lib.gv_posting_catalog_open(
            _cstr(base_dir, self._keepalive), sector_size
        )
        if self._cat == ffi.NULL:
            raise RuntimeError(f"failed to open posting catalog at {base_dir}")

    def close(self) -> None:
        if self._cat != ffi.NULL:
            lib.gv_posting_catalog_close(self._cat)
            self._cat = ffi.NULL

    def set_cache_mb(self, cache_size_mb: int) -> None:
        lib.gv_posting_catalog_set_cache_mb(self._cat, cache_size_mb)

    def cache_stats(self) -> PostingCacheStats:
        stats = ffi.new("GV_PostingCacheStats *")
        lib.gv_posting_catalog_get_cache_stats(self._cat, stats)
        return PostingCacheStats(
            cache_hits=int(stats.cache_hits),
            cache_misses=int(stats.cache_misses),
            cached_segments=int(stats.cached_segments),
            cache_capacity=int(stats.cache_capacity),
        )

    def segment_count(self) -> int:
        return int(lib.gv_posting_catalog_segment_count(self._cat))

    def head_live_count(self, head_id: int) -> int:
        return int(lib.gv_posting_catalog_head_live_count(self._cat, head_id))

    def reconcile_live_counts(self) -> None:
        if lib.gv_posting_catalog_reconcile_live_counts(self._cat) != 0:
            raise RuntimeError("posting catalog live_count reconcile failed")

    def set_auto_live_count(self, enabled: bool) -> None:
        lib.gv_posting_catalog_set_auto_live_count(self._cat, 1 if enabled else 0)

    def segment_live_count(self, head_id: int, sequence: int) -> int:
        return int(lib.gv_posting_catalog_segment_live_count(
            self._cat, head_id, sequence
        ))

    def append(
        self,
        head_id: int,
        vector_id: int,
        data: Sequence[float],
        *,
        version: int = 1,
        deleted: bool = False,
        payload_type: PostingPayloadType = PostingPayloadType.FLOAT,
        codes: Sequence[int] | None = None,
        pq_m: int = 0,
        pq_codebook: Sequence[float] | None = None,
    ) -> None:
        _ka: list = []
        dim = len(data)
        arr = ffi.new("float[]", list(data))
        _ka.append(arr)
        entry = ffi.new("GV_PostingWriteEntry *")
        entry.vector_id = vector_id
        entry.version = version
        entry.flags = lib.GV_POSTING_FLAG_DELETED if deleted else 0
        entry.data = arr

        code_arr = ffi.NULL
        if codes is not None:
            code_arr = ffi.new("uint8_t[]", [int(c) & 0xFF for c in codes])
            _ka.append(code_arr)
            entry.codes = code_arr
        else:
            entry.codes = ffi.NULL

        _ka.append(entry)

        if payload_type == PostingPayloadType.FLOAT:
            if lib.gv_posting_catalog_append_segment(
                self._cat, head_id, entry, 1, dim
            ) != 0:
                raise RuntimeError("posting catalog append failed")
            return

        params = ffi.new("GV_PostingSegmentParams *")
        params.payload_type = int(payload_type)
        params.pq_m = pq_m
        params.pq_codebook = ffi.NULL
        _ka.append(params)

        if payload_type == PostingPayloadType.PQ:
            if not pq_codebook or pq_m <= 0:
                raise ValueError("PQ append requires pq_m and pq_codebook")
            cb = ffi.new("float[]", list(pq_codebook))
            _ka.append(cb)
            params.pq_codebook = cb
            if codes is None:
                raise ValueError("PQ append requires pre-encoded codes")
            if len(codes) != pq_m or len(pq_codebook) != 256 * dim:
                raise ValueError("PQ append requires pq_m codes and 256 * dimension codebook values")

        if lib.gv_posting_catalog_append_segment_ex(
            self._cat, head_id, entry, 1, dim, params
        ) != 0:
            raise RuntimeError("posting catalog append failed")

    def materialize(self, head_id: int) -> list[PostingVector]:
        view = ffi.new("GV_PostingHeadView *")
        if lib.gv_posting_catalog_materialize_head(self._cat, head_id, view) != 0:
            raise RuntimeError("posting catalog materialize failed")
        try:
            out: list[PostingVector] = []
            for i in range(int(view.count)):
                e = view.entries[i]
                dim = int(view.dimension)
                data = [float(e.data[j]) for j in range(dim)]
                out.append(
                    PostingVector(
                        vector_id=int(e.vector_id),
                        version=int(e.version),
                        data=data,
                    )
                )
            return out
        finally:
            lib.gv_posting_head_view_free(view)
