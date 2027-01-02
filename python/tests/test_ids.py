"""String ids, columnar adds, imports and error reasons."""
from __future__ import annotations

import asyncio
import ctypes
import json
import tempfile
import unittest
import warnings
from pathlib import Path

from gigavector import (
    AsyncDatabase, BatchError, Database, DatabaseOpenError, DistanceType, DuplicateIdError, GigaVectorError,
    HNSWConfig, IndexType, IVFPQConfig, RetryPolicy,
)
from gigavector import _columns
from gigavector._ffi import ffi

try:
    import numpy as np
except ImportError:
    np = None


class StringIdTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "db")
            with Database.open(path, 3, IndexType.HNSW) as db:
                slot = db.add_vector([1, 0, 0], {"kind": "a", "n": 7}, id="doc-1")
                self.assertEqual(slot, 0)
                self.assertEqual(db.add_vector([0, 1, 0]), 1)
                row = db.get("doc-1")
                self.assertEqual((row.id, row.vector, row.index), ("doc-1", [1.0, 0.0, 0.0], 0))
                self.assertEqual(row.metadata, {"kind": "a", "n": "7", "chunk_id": "doc-1"})
                self.assertIsNone(db.get("nope"))
                self.assertIsNone(db.get(1).id)
                self.assertIsNone(db.get(99))
                hits = db.search([1, 0, 0], k=2)
                self.assertEqual([h.point_id for h in hits], ["doc-1", None])
                self.assertEqual(hits[0].id, 0)

                with self.assertRaises(DuplicateIdError):
                    db.add_vector([1, 1, 1], id="doc-1")
                new = db.upsert("doc-1", [0, 0, 1], {"kind": "b"})
                self.assertNotEqual(new, 0)
                self.assertEqual(db.get("doc-1").metadata, {"kind": "b", "chunk_id": "doc-1"})
                with self.assertRaises(ValueError):
                    db.upsert("doc-1", [0, float("nan"), 1])
                self.assertEqual(db.get("doc-1").vector, [0.0, 0.0, 1.0])
                self.assertEqual(db.live_count, 2)

                db.update_vector("doc-1", [0, 0, 2])
                db.update_metadata("doc-1", {"extra": True})
                row = db.get("doc-1")
                self.assertEqual((row.vector, row.metadata["kind"], row.metadata["extra"]), ([0.0, 0.0, 2.0], "b", "true"))
                db.upsert(row.id + "-copy", row.vector, row.metadata)
                self.assertEqual(db.get("doc-1-copy").id, "doc-1-copy")
            with Database.open(path, 3, IndexType.HNSW) as db:
                self.assertEqual(db.get("doc-1").vector, [0.0, 0.0, 2.0])
                db.compact()
                self.assertEqual(db.get("doc-1").vector, [0.0, 0.0, 2.0])
                self.assertTrue(db.delete("doc-1"))
                self.assertFalse(db.delete("doc-1"))
                self.assertIsNone(db.get("doc-1"))
                with self.assertRaises(GigaVectorError):
                    db.delete_vector("doc-1")
                with self.assertRaises(GigaVectorError):
                    db.update_vector("doc-1", [1, 1, 1])

    def test_other_searches_carry_the_id(self):
        with Database.open(None, 2, IndexType.FLAT) as db:
            db.add_vector([1, 0], {"n": 1}, id="x")
            db.add_vector([0, 1], {"n": 2}, id="y")
            for hits in (db.search_with_filter_expr([1, 0], 1, filter_expr="n == 1"),
                         db.range_search([1, 0], 0.5), db.search_batch([[1, 0]], 1)[0],
                         db.search([1, 0], 1, DistanceType.COSINE, ("n", "1"))):
                self.assertEqual([h.point_id for h in hits], ["x"])

    def test_async(self):
        async def run():
            async with await AsyncDatabase.async_open(None, 2, IndexType.FLAT) as db:
                self.assertEqual(await db.add_vector([1, 0], {"a": 1}, id="x"), 0)
                await db.upsert("x", [0, 1])
                self.assertEqual((await db.get("x")).vector, [0.0, 1.0])
                self.assertEqual(await db.add_vectors([[1, 1]], ids=["z"]), [2])
                self.assertTrue(await db.delete("x"))
        asyncio.run(run())


class ColumnTests(unittest.TestCase):
    def test_lists(self):
        with Database.open(None, 2, IndexType.FLAT) as db:
            slots = db.add_vectors([[1, 2], [3, 4], [5, 6]], ids=["a", None, "é"], metadata={
                "n": [1, 2, 3], "f": [0.5, float("nan"), 2.0], "on": [True, False, True],
                "s": ["x", None, ""], "mix": [1, "two", None]})
            self.assertEqual(slots, [0, 1, 2])
            self.assertEqual(db.get("a").metadata,
                             {"chunk_id": "a", "n": "1", "f": "0.5", "on": "true", "s": "x", "mix": "1"})
            self.assertEqual(db.get(1).metadata, {"n": "2", "on": "false", "mix": "two"})
            self.assertEqual(db.get("é").metadata, {"chunk_id": "é", "n": "3", "f": "2.0", "on": "true", "s": ""})
            db.add_vectors([[7, 8], [9, 9]], metadata=[{"k": 2.0}, None])
            self.assertEqual((db.get(3).metadata, db.get(4).metadata), ({"k": "2.0"}, {}))
            self.assertEqual(db.add_vectors([]), [])

    def test_refusals(self):
        with Database.open(None, 2, IndexType.FLAT) as db:
            db.add_vector([1, 1], id="a")
            with self.assertRaises(BatchError) as caught:
                db.add_vectors([[1, 2], [3, 4]], ids=["a", "b"])
            self.assertEqual((caught.exception.indices, caught.exception.statuses), ([None, 1], [-5, 0]))
            self.assertIn("already in use", str(caught.exception))
            self.assertEqual(db.live_count, 2)
            with self.assertRaises(ValueError):
                db.add_vectors([[1, 2], [float("inf"), 4]])
            with self.assertRaises(ValueError):
                db.add_vectors([[1, 2], [3]])
            for bad in ({"ids": ["only one"]}, {"metadata": [{}]}, {"metadata": {"k": [1]}}):
                with self.assertRaises(ValueError):
                    db.add_vectors([[1, 2], [3, 4]], **bad)
            self.assertEqual(db.live_count, 2)
            self.assertEqual(db.upsert_vectors(["a", "b"], [[7, 7], [8, 8]]), [2, 3])
            self.assertEqual((db.live_count, db.get("a").vector), (2, [7.0, 7.0]))

    @unittest.skipIf(np is None, "numpy not installed")
    def test_numpy(self):
        rows = 3000
        rng = np.random.default_rng(1)
        vectors = rng.random((rows, 8), dtype=np.float32)
        with Database.open(None, 8, IndexType.HNSW) as db:
            added = db.add_table({
                "id": np.char.add("r", np.arange(rows).astype(str)), "vector": vectors.astype(np.float64),
                "year": np.arange(rows, dtype=np.int16), "score": np.where(np.arange(rows) % 2, np.nan, 0.25),
                "big": np.full(rows, 2**64 - 1, dtype=np.uint64), "even": np.arange(rows) % 2 == 0,
                "name": np.array(["ünï", "b"] * (rows // 2), dtype=object)})
            self.assertEqual(added, rows)
            row = db.get("r2")
            self.assertEqual(row.metadata, {"chunk_id": "r2", "year": "2", "score": "0.25", "even": "true",
                                            "big": str(2**64 - 1), "name": "ünï"})
            np.testing.assert_array_equal(np.array(row.vector, dtype=np.float32), vectors[2])
            self.assertNotIn("score", db.get("r3").metadata)
            self.assertEqual(db.search(vectors[2999], 1)[0].point_id, "r2999")
            with self.assertRaises(ValueError):
                db.add_vectors(np.zeros((2, 7)))

    def test_arrow_stream(self):
        class Table:
            """Exports two record batches the way pyarrow, polars and duckdb do."""

            def __init__(self, *batches):
                self.batches, self.released, self.keep = list(batches), 0, []

            def __arrow_c_stream__(self, requested_schema=None):
                def release(_):
                    self.released += 1
                on_schema = ffi.callback("void(struct ArrowSchema *)", release)
                on_array = ffi.callback("void(struct ArrowArray *)", release)

                @ffi.callback("int(struct ArrowArrayStream *, struct ArrowSchema *)")
                def get_schema(_, out):
                    out[0] = self.batches[0][1][0]
                    out.release = on_schema
                    return 0

                @ffi.callback("int(struct ArrowArrayStream *, struct ArrowArray *)")
                def get_next(_, out):
                    out.release = ffi.NULL
                    if self.batches:
                        self.keep.append(self.batches.pop(0))
                        out[0] = self.keep[-1][2][0]
                        out.release = on_array
                    return 0
                stream = ffi.new("struct ArrowArrayStream *", {"get_schema": get_schema, "get_next": get_next})
                self.keep += [on_schema, on_array, get_schema, get_next, stream]
                new = ctypes.pythonapi.PyCapsule_New
                new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
                return new(int(ffi.cast("uintptr_t", stream)), b"arrow_array_stream", None)

        def batch(first, **columns):
            built = _columns.batch([[first, 0], [first, 1]], 2, None, columns)
            built[1].children[0].name = name = ffi.new("char[]", b"vector")
            built[0].keep.append(name)
            return built

        with Database.open(None, 2, IndexType.FLAT) as db:
            table = Table(batch(1, id=["a", "b"], n=[1, 2]), batch(2, id=["c", "d"], n=[3, 4]))
            self.assertEqual(db.add_table(table), 4)
            self.assertEqual(table.released, 3)
            self.assertEqual((db.get("d").vector, db.get("d").metadata["n"]), ([2.0, 1.0], "4"))
            self.assertEqual(db.add_table(Table(batch(5, id=["a", "d"], n=[1, 2])), upsert=True), 2)
            self.assertEqual(db.live_count, 4)
            with self.assertRaisesRegex(GigaVectorError, "embedding"):
                db.add_table(Table(batch(1)), vector_column="embedding")
            with self.assertRaises(TypeError):
                db.add_table([1, 2])


class ImportTests(unittest.TestCase):
    def test_jsonl_keeps_everything(self):
        with tempfile.TemporaryDirectory() as tmp, Database.open(None, 2, IndexType.FLAT) as db:
            path = Path(tmp) / "rows.jsonl"
            rows = [{"vector": [1, 0], "metadata": {"n": 7, "f": 0.1, "ok": True, "tags": ["a"], "s": "x"}},
                    {"id": "k", "vector": [0, 1], "metadata": {"big": 2**53 + 1}}]
            path.write_text("\n".join(map(json.dumps, rows)) + "\n")
            report = db.import_jsonl(str(path))
            self.assertEqual((report, report.imported, report.errors), (0, 2, 0))
            self.assertEqual(db.get(0).metadata, {"n": "7", "f": "0.1", "ok": "true", "tags": '["a"]', "s": "x"})
            self.assertEqual(db.get("k").metadata, {"big": str(2**53 + 1), "chunk_id": "k"})
            path.write_text('{"vector": [1]}\n{"vector": [1, 2]}\n')
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                self.assertEqual(db.import_jsonl(str(path)).errors, 1)
            self.assertEqual(seen[0].filename, __file__)
            with self.assertRaises(GigaVectorError):
                db.import_jsonl(str(Path(tmp) / "absent.jsonl"))
            with self.assertRaises(GigaVectorError):
                db.import_csv(str(Path(tmp) / "absent.csv"))


class ErrorTests(unittest.TestCase):
    def test_open_says_why(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "db")
            with Database.open(path, 3, IndexType.HNSW) as db:
                db.add_vector([1, 2, 3])
                db.save()
                with self.assertRaisesRegex(DatabaseOpenError, "already open"):
                    Database.open(path, 3, IndexType.HNSW)
            with self.assertRaisesRegex(DatabaseOpenError, "requested 4 but file has 3"):
                Database.open(path, 4, IndexType.HNSW)
            with self.assertRaisesRegex(RuntimeError, "index-type mismatch"):
                Database.open(path, 3, IndexType.FLAT)
            with self.assertRaisesRegex(DatabaseOpenError, "No such file"):
                Database.open_mmap(path + "-absent", 3)
            Path(path).write_bytes(b"not a database, but long enough to look at")
            with self.assertRaisesRegex(DatabaseOpenError, "corrupt"):
                Database.open(path, 3, IndexType.HNSW)
        with self.assertRaisesRegex(DatabaseOpenError, "configuration"):
            Database.open(None, 4, IndexType.IVFPQ, ivfpq_config=IVFPQConfig(m=3))

    def test_retry_policy_is_used(self):
        policy = RetryPolicy(max_retries=0)
        with Database.open(None, 2, IndexType.HNSW, HNSWConfig(), retry_policy=policy) as db:
            self.assertIs(db._retry_policy, policy)

    def test_open_with_metric(self):
        with Database.open(None, 2, IndexType.HNSW, metric=DistanceType.COSINE) as db:
            db.add_vectors([[9, 9], [1, 0]])
            self.assertEqual(db.search([1, 1], 1, DistanceType.COSINE)[0].id, 0)


if __name__ == "__main__":
    unittest.main()
