"""Smoke tests for subsystems whose gv_* CFFI symbols were previously unexported.

These exercise the forwarding wrappers end-to-end so a future regression (a
subsystem's gv_ symbol going missing again) fails loudly instead of only
surfacing when a user calls the affected class.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

import gigavector as gv
from gigavector import _core


def setUpModule() -> None:
    if sys.platform == "win32":
        raise unittest.SkipTest("subsystem CFFI bindings need Windows-native validation (cross-DLL heap)")


class TestPayloadIndex(unittest.TestCase):
    def test_add_insert_counts(self) -> None:
        pi = gv.PayloadIndex()
        pi.add_field("age", gv.FieldType.INT)
        self.assertEqual(pi.field_count, 1)
        pi.insert_int(1, "age", 30)
        pi.insert_int(2, "age", 40)
        self.assertEqual(pi.total_entries, 2)


class TestPointIDMap(unittest.TestCase):
    def test_set_get_contains(self) -> None:
        m = gv.PointIDMap()
        m.set("doc-a", 10)
        m.set("doc-b", 20)
        self.assertEqual(m.get("doc-a"), 10)
        self.assertIn("doc-b", m)
        self.assertEqual(len(m), 2)
        self.assertEqual(m.reverse_lookup(20), "doc-b")

    def test_generate_uuid(self) -> None:
        u = gv.PointIDMap.generate_uuid()
        self.assertIsInstance(u, str)
        self.assertGreater(len(u), 0)


class TestSchema(unittest.TestCase):
    def test_add_field(self) -> None:
        s = gv.Schema()
        s.add_field("name", gv.SchemaFieldType.STRING)
        self.assertEqual(s.field_count, 1)
        self.assertTrue(s.has_field("name"))


class TestTimeTravel(unittest.TestCase):
    def setUp(self) -> None:
        self.mgr = gv.TimeTravelManager()
        self.addCleanup(self.mgr.close)
        self.first = self.mgr.record_insert(7, [1.0, 2.0])
        self.second = self.mgr.record_update(7, [1.0, 2.0], [3.0, 4.0])
        self.third = self.mgr.record_delete(7, [3.0, 4.0])

    def test_query_at_version(self) -> None:
        self.assertEqual(self.mgr.query_at_version(self.first, 7, 2), [1.0, 2.0])
        self.assertEqual(self.mgr.query_at_version(self.second, 7, 2), [3.0, 4.0])
        self.assertIsNone(self.mgr.query_at_version(self.third, 7, 2))
        self.assertIsNone(self.mgr.query_at_version(self.first, 8, 2))
        with self.assertRaises(RuntimeError):
            self.mgr.query_at_version(0, 7, 2)

    def test_query_at_timestamp(self) -> None:
        mgr = gv.TimeTravelManager()
        self.addCleanup(mgr.close)
        mgr.record_insert(7, [1.0, 2.0])
        when = mgr.list_versions()[0].timestamp
        self.assertEqual(mgr.query_at_timestamp(when, 7, 2), [1.0, 2.0])
        self.assertIsNone(mgr.query_at_timestamp(when, 8, 2))
        self.assertIsNone(mgr.query_at_timestamp(when - 1, 7, 2))
        with self.assertRaises(RuntimeError):
            mgr.query_at_timestamp(when, 7, 0)


class TestInferenceEngine(unittest.TestCase):
    def test_add_after_first_row(self) -> None:
        answers = [0, 1, -1]
        real = _core.lib

        class Lib:
            def __getattr__(self, name):
                return getattr(real, name)

            def gv_inference_add(self, eng, text, metadata):
                return answers.pop(0)

        db = gv.Database.open(None, dimension=3, index=gv.IndexType.FLAT)
        eng = gv.InferenceEngine(db, gv.InferenceConfig(api_key="test-key-1234567890", dimension=3))
        with mock.patch.object(_core, "lib", Lib()):
            eng.add("first")
            eng.add("second")
            with self.assertRaises(RuntimeError):
                eng.add("refused")
        db.close()


class TestGroupedSearch(unittest.TestCase):
    def test_groups_and_hits(self) -> None:
        db = gv.Database.open(None, dimension=3, index=gv.IndexType.FLAT)
        for i, color in enumerate(("red", "blue", "red", "red")):
            db.add_vector([float(i), 0.0, 0.0], {"color": color})
        groups = gv.GroupedSearch.search(db._db, [0.0, 0.0, 0.0], gv.GroupSearchConfig("color", hits_per_group=2))
        self.assertEqual([(g.group_value, [(h.index, h.distance) for h in g.hits]) for g in groups],
                         [("red", [(0, 0.0), (2, 2.0)]), ("blue", [(1, 1.0)])])
        db.close()


class TestHybridSearch(unittest.TestCase):
    def test_dense_sparse_fusion(self) -> None:
        db = gv.Database.open(None, dimension=3, index=gv.IndexType.FLAT)
        docs = {0: "the quick brown fox", 1: "lazy dog sleeps", 2: "quick fox runs fast"}
        vecs = {0: [1.0, 0.0, 0.0], 1: [0.0, 1.0, 0.0], 2: [0.9, 0.1, 0.0]}
        for i in sorted(docs):
            db.add_vector(vecs[i])
        bm = gv.BM25Index()
        for i in sorted(docs):
            bm.add_document(i, docs[i])
        hs = gv.HybridSearcher(db, bm)
        res = hs.search(query_vector=[1.0, 0.0, 0.0], query_text="quick fox", k=3)
        self.assertEqual(len(res), 3)
        self.assertEqual(res[0].vector_index, 0)
        self.assertGreater(res[0].combined_score, res[1].combined_score)


class TestFullText(unittest.TestCase):
    def test_index_and_search(self) -> None:
        idx = gv.FTIndex()
        corpus = {
            1: "the quick brown fox jumps",
            2: "a lazy dog sleeps all day",
            3: "quick foxes are clever animals",
        }
        for doc_id, text in corpus.items():
            idx.add_document(doc_id, text)
        hits = idx.search("quick fox", 5)
        found = {h.doc_id for h in hits}
        self.assertIn(1, found)
        self.assertNotIn(2, found)


class TestMultiVector(unittest.TestCase):
    def test_add_and_search(self) -> None:
        mv = gv.MultiVecIndex(dimension=3)
        mv.add_document(1, [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]])
        mv.add_document(2, [[0.0, 1.0, 0.0], [0.0, 0.9, 0.1]])
        res = mv.search([1.0, 0.0, 0.0], k=2)
        self.assertEqual(res[0].doc_id, 1)


class TestAuth(unittest.TestCase):
    def test_api_key_lifecycle(self) -> None:
        am = gv.AuthManager()
        key, key_id = am.generate_api_key("service-account")
        self.assertTrue(key and key_id)
        result, identity = am.verify_api_key(key)
        self.assertEqual(int(result), 0)
        self.assertIsNotNone(identity)
        bad_result, _ = am.verify_api_key("totally-invalid-key")
        self.assertNotEqual(int(bad_result), 0)


class TestRBAC(unittest.TestCase):
    def test_role_grant_and_check(self) -> None:
        m = gv.RBACManager()
        m.create_role("reader")
        m.add_rule("reader", "collection:docs", int(gv.Permission.READ))
        m.assign_role("alice", "reader")
        self.assertTrue(m.check("alice", "collection:docs", gv.Permission.READ))
        self.assertFalse(m.check("bob", "collection:docs", gv.Permission.READ))


class TestQuantization(unittest.TestCase):
    def test_train_encode_distance(self) -> None:
        import random

        dim, n = 8, 200
        random.seed(1)
        vectors = [[random.random() for _ in range(dim)] for _ in range(n)]
        cb = gv.QuantCodebook.train(vectors, gv.QuantConfig())
        codes = cb.encode(vectors[0])
        self.assertGreater(len(codes), 0)
        self.assertLessEqual(cb.distance(vectors[0], codes), cb.distance(vectors[1], codes))
        self.assertGreater(cb.memory_ratio(dim), 1.0)


class TestVectorLengths(unittest.TestCase):
    """C reads a fixed number of floats, so a vector of another length must not reach it."""

    def refuse(self, call, *args, **kwargs) -> None:
        with self.assertRaises(ValueError):
            call(*args, **kwargs)

    def test_muvera(self) -> None:
        enc = gv.MuveraEncoder(gv.MuveraConfig(token_dimension=4))
        full = [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]
        want = enc.encode(full)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "muvera")
            enc.save(path)
            again = gv.MuveraEncoder.load(path)
        self.assertEqual(again.encode(full), want)
        for e in (enc, again):
            self.refuse(e.encode, [[1.0, 2.0]])
            self.refuse(e.encode, [[1.0, 2.0, 3.0, 4.0], [1.0]])
        default = gv.MuveraEncoder(gv.MuveraConfig(token_dimension=0))
        self.assertEqual(len(default.encode([[0.5] * 128])), default.output_dimension)

    def test_saved_dimension_on_big_endian(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sys, "byteorder", "big"):
            path = os.path.join(tmp, "embedded")
            gv.EmbeddedDB(gv.EmbeddedConfig(dimension=3, index_type=gv.EmbeddedIndexType.FLAT)).save(path)
            self.refuse(gv.EmbeddedDB.load(path).add, [1.0])
            gv.EmbeddedDB.load(path).add([1.0, 2.0, 3.0])

    def test_late_interaction(self) -> None:
        idx = gv.LateInteractionIndex(gv.LateInteractionConfig(token_dimension=4))
        self.refuse(idx.add_doc, [[1.0, 2.0]])
        idx.add_doc([[1.0, 2.0, 3.0, 4.0]])
        self.refuse(idx.search, [[1.0]], 1)
        self.assertEqual(len(idx.search([[1.0, 2.0, 3.0, 4.0]], 1)), 1)

    def test_codebooks(self) -> None:
        rows = [[float(i), 0.0, 1.0, float(-i)] for i in range(16)]
        cb = gv.Codebook(4, 2, 2)
        self.refuse(cb.train, [[1.0]] * 16)
        cb.train(rows)
        self.refuse(cb.encode, [1.0])
        self.refuse(cb.decode, b"\x00")
        self.assertEqual(len(cb.decode(cb.encode(rows[0]))), 4)
        self.refuse(gv.QuantCodebook.train, [[1.0, 2.0], [1.0]])
        self.refuse(gv.QuantCodebook.train(rows).distance, rows[0], b"")

    def test_embedded(self) -> None:
        db = gv.EmbeddedDB(gv.EmbeddedConfig(dimension=3, index_type=gv.EmbeddedIndexType.FLAT))
        db.add([1.0, 2.0, 3.0])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "embedded")
            db.save(path)
            again = gv.EmbeddedDB.load(path)
        for d in (db, again):
            self.refuse(d.add, [1.0])
            self.refuse(d.search, [1.0], 1)
            self.assertEqual(d.search([1.0, 2.0, 3.0], 1)[0].index, 0)

    def test_database_queries(self) -> None:
        db = gv.Database.open(None, dimension=3, index=gv.IndexType.FLAT)
        db.add_vector([1.0, 0.0, 0.0], {"color": "red"})
        hybrid = gv.HybridSearcher(db, gv.BM25Index())
        self.refuse(hybrid.search, [1.0], None, 1)
        self.refuse(hybrid.search_with_stats, [1.0], None, 1)
        self.refuse(hybrid.search_vector_only, [1.0], 1)
        self.refuse(db.evaluate_recall, [[1.0]], 1)
        self.refuse(gv.search_with_threshold, db, [1.0], 1, 0, 1.0)
        self.refuse(gv.GroupedSearch.search, db._db, [1.0], gv.GroupSearchConfig(group_by="color"))
        txn = db.begin()
        self.refuse(txn.search, [1.0], 1)
        txn.rollback()

    def test_rows(self) -> None:
        short = [[1.0, 2.0, 3.0], [1.0]]
        multi = gv.MultiVecIndex(dimension=3)
        self.refuse(multi.add_document, 1, short)
        self.refuse(multi.search, [1.0], 1)
        self.refuse(gv.SnapshotManager().create_snapshot, short, 3)
        self.refuse(gv.VersionManager().create_version, short, 3)
        self.refuse(gv.Migration, short, 3, gv.IndexType.FLAT)
        self.refuse(gv.DiskANNIndex(3).build, short)
        self.refuse(gv.TimeTravelManager().record_update, 0, [1.0, 2.0], [1.0])
        self.refuse(gv.mmr_rerank, [1.0, 2.0], [[1.0]], [0], [0.5], 1)
        self.refuse(gv.mmr_rerank, [1.0, 2.0], [[1.0, 2.0]], [0, 1], [0.5], 1)

    def test_mvcc(self) -> None:
        mgr = gv.MVCCManager(3)
        txn = mgr.begin()
        self.refuse(txn.add_vector, [1.0])
        slot = txn.add_vector([1.0, 2.0, 3.0])
        self.refuse(txn.get_vector, slot, 1)
        self.assertEqual(txn.get_vector(slot, 3), [1.0, 2.0, 3.0])

    def test_gpu(self) -> None:
        ctx = gv.GPUContext()
        self.refuse(gv.GPUIndex, ctx, [[1.0, 2.0], [1.0]])
        idx = gv.GPUIndex(ctx, [[1.0, 2.0]])
        self.refuse(idx.add, [[1.0]])
        self.refuse(idx.search, [1.0], gv.GPUSearchParams(k=1))

    def test_posting_codes(self) -> None:
        pq = {"payload_type": gv.PostingPayloadType.PQ, "pq_m": 2}
        with tempfile.TemporaryDirectory() as tmp, gv.PostingCatalog(tmp) as cat:
            self.refuse(cat.append, 0, 1, [1.0, 2.0], codes=[1], pq_codebook=[0.0] * 512, **pq)
            self.refuse(cat.append, 0, 1, [1.0, 2.0], codes=[1, 2], pq_codebook=[0.0], **pq)
            cat.append(0, 1, [1.0, 2.0], codes=[1, 2], pq_codebook=[0.0] * 512, **pq)
            self.assertEqual(cat.segment_count(), 1)


if __name__ == "__main__":
    unittest.main()
