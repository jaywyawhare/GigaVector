"""Internal: columnar rows (numpy arrays, plain lists, Arrow tables) as Arrow C structs for db_add_arrow."""
from __future__ import annotations

import ctypes
import itertools
import math
from array import array
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from ._ffi import ffi

try:
    import numpy as _np
except ImportError:
    _np = None

CData = Any
ID_COLUMN = b"\x01id"
_NP_FORMATS = {"i": (("int64", "l"),), "u": (("uint64", "L"),), "f": (("float64", "g"), ("float32", "f"))}


class _Batch:
    """A hand-built record batch: two C structs and the buffers they point into."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.matrix: Any = None
        self.keep: list[Any] = []
        self.schemas: list[CData] = []
        self.arrays: list[CData] = []

    def _array(self, length: int, buffers: Sequence[Any], null_count: int = 0) -> CData:
        pointers = [ffi.NULL if b is None else ffi.cast("const void *", ffi.from_buffer(b)) for b in buffers]
        held = ffi.new("const void *[]", pointers)
        out = ffi.new("struct ArrowArray *", {
            "length": length, "null_count": null_count, "n_buffers": len(pointers), "buffers": held})
        self.keep.extend((buffers, held, out))
        return out

    def _schema(self, name: str, fmt: str) -> CData:
        c_name, c_fmt = ffi.new("char[]", name.encode()), ffi.new("char[]", fmt.encode())
        out = ffi.new("struct ArrowSchema *", {"name": c_name, "format": c_fmt})
        self.keep.extend((c_name, c_fmt, out))
        return out

    def _nest(self, schema: CData, arr: CData, schemas: list[CData], arrays: list[CData]) -> None:
        kids, kid_arrays = ffi.new("struct ArrowSchema *[]", schemas), ffi.new("struct ArrowArray *[]", arrays)
        self.keep.extend((kids, kid_arrays))
        schema.n_children = arr.n_children = len(schemas)
        schema.children, arr.children = kids, kid_arrays

    def add_vectors(self, name: str, buffer: Any, dim: int) -> None:
        """Add a row-major float32 matrix as a fixed-size list column."""
        schema, arr = self._schema(name, f"+w:{dim}"), self._array(self.length, [None])
        self._nest(schema, arr, [self._schema("item", "f")], [self._array(self.length * dim, [None, buffer])])
        self.schemas.append(schema)
        self.arrays.append(arr)

    def add_column(self, name: str, values: Any) -> None:
        """Add one id or metadata column; None and float NaN are nulls."""
        fmt, buffers, nulls = _column(values)
        if len(values) != self.length:
            raise ValueError(f"column {name!r} has {len(values)} values for {self.length} vectors")
        self.schemas.append(self._schema(name, fmt))
        self.arrays.append(self._array(self.length, buffers, nulls))

    def finish(self) -> tuple[CData, CData]:
        schema, arr = self._schema("", "+s"), self._array(self.length, [None])
        self._nest(schema, arr, self.schemas, self.arrays)
        return schema, arr


def _bits(flags: Sequence[Any]) -> bytes:
    """Pack truth values into an Arrow bitmap."""
    if _np is not None:
        return _np.packbits(_np.asarray(flags, dtype=bool), bitorder="little").tobytes()
    out = bytearray((len(flags) + 7) // 8)
    for i, on in enumerate(flags):
        if on:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _strings(values: Sequence[Any]) -> tuple[Any, Any]:
    """64-bit offsets and UTF-8 data of an all-``str`` or all-``bytes`` sequence."""
    if _np is not None and values:
        glue: Any = b"\0" if isinstance(values[0], bytes) else "\0"
        joined = glue.join(values)
        raw = _np.frombuffer((joined if isinstance(joined, bytes) else joined.encode()) + b"\0", dtype=_np.uint8)
        ends = _np.flatnonzero(raw == 0)
        if len(ends) != len(values):
            raise ValueError("strings must not contain NUL characters")
        offsets = _np.zeros(len(values) + 1, dtype=_np.int64)
        offsets[1:] = ends - _np.arange(len(values))
        return offsets, raw[raw != 0].tobytes() or b"\0"
    parts = [v if isinstance(v, bytes) else v.encode() for v in values]
    return array("q", itertools.accumulate(map(len, parts), initial=0)), b"".join(parts) or b"\0"


def _text(value: Any) -> str | bytes:
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, (str, bytes)) else str(value)


def _column(values: Any) -> tuple[str, list[Any], int]:
    """Arrow format, buffers and null count of a numpy array or a Python sequence."""
    if _np is not None and isinstance(values, _np.ndarray):
        if values.ndim != 1:
            raise ValueError("a metadata column must be one-dimensional")
        kind = values.dtype.kind
        if kind == "b":
            return "b", [None, _bits(values)], 0
        for dtype, fmt in _NP_FORMATS.get(kind, ()):
            if fmt == "f" and values.dtype != _np.float32:
                continue
            if fmt == "g" and values.dtype == _np.float32:
                continue
            data = _np.ascontiguousarray(values, dtype=dtype)
            missing = _np.isnan(data) if kind == "f" else None
            nulls = int(missing.sum()) if missing is not None else 0
            return fmt, [_bits(~missing) if nulls else None, data], nulls
        values = (values.astype(str) if kind in "mM" else values).tolist()
    elif not isinstance(values, (list, tuple)):
        values = values.tolist() if hasattr(values, "tolist") else list(values)
    kinds = set(map(type, values))
    if kinds == {int}:
        try:
            return "l", [None, array("q", values)], 0
        except OverflowError:
            pass
    if kinds == {bool}:
        return "b", [None, _bits(values)], 0
    if kinds == {float}:
        missing = [v != v for v in values]
        nulls = sum(missing)
        return "g", [_bits([not m for m in missing]) if nulls else None, array("d", values)], nulls
    validity, nulls = None, 0
    if type(None) in kinds or float in kinds:
        present = [v is not None and v == v for v in values]
        nulls = len(values) - sum(present)
        if nulls:
            validity = _bits(present)
            values = [v if ok else "" for v, ok in zip(values, present)]
    if kinds != {str} and kinds != {bytes}:
        values = [_text(v) for v in values]
        if any(isinstance(v, bytes) for v in values):
            values = [v if isinstance(v, bytes) else v.encode() for v in values]
    offsets, data = _strings(values)
    return "U", [validity, offsets, data], nulls


def matrix(vectors: Any, dim: int) -> tuple[Any, int]:
    """Row-major float32 buffer and row count of a numpy array or an iterable of rows."""
    if _np is not None and hasattr(vectors, "shape"):
        arr = _np.ascontiguousarray(vectors, dtype=_np.float32)
        if arr.ndim != 2 or (arr.shape[1] != dim and arr.shape[0]):
            raise ValueError("all vectors must have the configured dimension")
        return arr, int(arr.shape[0])
    flat, rows = array("f"), 0
    for row in vectors:
        if len(row) != dim:
            raise ValueError("all vectors must have the configured dimension")
        flat.extend(row if isinstance(row, (list, tuple, array)) else map(float, row))
        rows += 1
    return flat, rows


def finite(buffer: Any) -> bool:
    """True when a buffer from :func:`matrix` holds no NaN or infinity."""
    if _np is not None:
        return bool(_np.isfinite(_np.asarray(buffer)).all())
    return all(map(math.isfinite, buffer))


def batch(vectors: Any, dim: int, ids: Any, columns: Mapping[str, Any]) -> tuple[_Batch, CData, CData, int]:
    """Build the record batch ``vector``, ``id`` and one column per metadata key (the names used for lookup)."""
    buffer, rows = matrix(vectors, dim)
    out = _Batch(rows)
    out.matrix = buffer
    out.add_vectors("", buffer, dim)
    for name, values in columns.items():
        if not name:
            raise ValueError("metadata column names must not be empty")
        out.add_column(name, values)
    if ids is not None:
        out.add_column(ID_COLUMN.decode(), ids)
    schema, arr = out.finish()
    return out, schema, arr, rows


_capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_capsule_pointer.restype = ctypes.c_void_p
_capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def _capsule(capsule: Any, name: bytes, ctype: str) -> CData:
    return ffi.cast(ctype, _capsule_pointer(capsule, name))


def arrow_batches(table: Any) -> Iterator[tuple[CData, CData]]:
    """Yield (schema, record batch) pairs from an object that exports Arrow data."""
    if hasattr(table, "__arrow_c_stream__"):
        capsule = table.__arrow_c_stream__()
        stream = _capsule(capsule, b"arrow_array_stream", "struct ArrowArrayStream *")
        schema = ffi.new("struct ArrowSchema *")
        if stream.get_schema(stream, schema) != 0:
            raise RuntimeError(_stream_error(stream))
        try:
            while True:
                arr = ffi.new("struct ArrowArray *")
                if stream.get_next(stream, arr) != 0:
                    raise RuntimeError(_stream_error(stream))
                if arr.release == ffi.NULL:
                    return
                try:
                    yield schema, arr
                finally:
                    arr.release(arr)
        finally:
            schema.release(schema)
            del capsule
    elif hasattr(table, "__arrow_c_array__"):
        capsules = table.__arrow_c_array__()
        yield (_capsule(capsules[0], b"arrow_schema", "struct ArrowSchema *"),
               _capsule(capsules[1], b"arrow_array", "struct ArrowArray *"))
        del capsules
    else:
        raise TypeError("expected a dict of columns, or an object that exports Arrow data "
                        "(pyarrow, polars, duckdb, or pandas with pyarrow installed)")


def _stream_error(stream: CData) -> str:
    text = stream.get_last_error(stream)
    return "reading the Arrow stream failed" + (f": {ffi.string(text).decode()}" if text != ffi.NULL else "")


def column_names(schema: CData) -> list[str]:
    return [ffi.string(schema.children[i].name).decode() if schema.children[i].name != ffi.NULL else ""
            for i in range(schema.n_children)]
