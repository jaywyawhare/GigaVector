"""Text and hybrid search over the index a database owns."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gigavector import Database, FusionType, GigaVectorError, HybridConfig, HybridSearcher, IndexType

ROWS = [
    ("whale", [1, 0, 0], "the white whale swims in the deep sea", "sea"),
    ("ship", [0, 1, 0], "a ship chases the whale across the sea", "sea"),
    ("cat", [0, 0, 1], "a cat sleeps on the warm roof", "land"),
    ("plain", [1, 1, 0], None, "land"),
]


def fill(db: Database) -> None:
    for name, vector, text, kind in ROWS:
        db.add_vector(vector, {"kind": kind, **({"text": text} if text else {})}, id=name)


class TextSearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "db")

    def test_text(self):
        with Database.open(self.path, 3, IndexType.HNSW) as db:
            fill(db)
            self.assertIsNone(db.text_field)
            with self.assertRaises(GigaVectorError):
                db.search_text("whale")
            with self.assertRaises(GigaVectorError):
                db.disable_text_search()
            db.enable_text_search("text")
            self.assertEqual(db.text_field, "text")
            hits = db.search_text("whale")
            self.assertEqual({h.id for h in hits}, {"whale", "ship"})
            self.assertTrue(hits[0].score >= hits[1].score > 0)
            self.assertEqual(db.get(hits[0].index).id, hits[0].id)
            self.assertEqual([h.id for h in db.search_text("white whale", phrase=True)], ["whale"])
            self.assertEqual([h.id for h in db.search_text("roo", prefix="last")], ["cat"])
            self.assertEqual(db.search_text("roo"), [])
            self.assertEqual([h.id for h in db.search_text("rofo", fuzzy="auto")], ["cat"])
            self.assertEqual(db.search_text("whale", where={"kind": "land"}), [])
            self.assertEqual(len(db.search_text("whale", where={"kind": "sea"})), 2)
            for wrong in ({"prefix": "all"}, {"fuzzy": 3}):
                with self.assertRaises(ValueError):
                    db.search_text("whale", **wrong)
            self.assertIn("[cat]", db.highlight("cat", "cat", pre_tag="[", post_tag="]"))
            self.assertIsNone(db.highlight("plain", "cat"))
            self.assertIsNone(db.highlight("nobody", "cat"))
            db.upsert("cat", [0, 0, 1], {"text": "a dog sleeps"})
            self.assertEqual(db.search_text("cat"), [])
            db.delete_vector(db.get("whale").index)
            db.compact()
            self.assertEqual([h.id for h in db.search_text("whale")], ["ship"])
        with Database.open(self.path, 3, IndexType.HNSW) as db:
            self.assertEqual((db.text_field, [h.id for h in db.search_text("whale")]), ("text", ["ship"]))
            db.disable_text_search()
            self.assertIsNone(db.text_field)

    def test_hybrid(self):
        with Database.open(self.path, 3, IndexType.HNSW) as db:
            fill(db)
            with self.assertRaises(GigaVectorError):
                db.search_hybrid([1, 0, 0], "whale")
            db.enable_text_search("text")
            hits = db.search_hybrid([1, 0, 0], "whale", k=4)
            self.assertEqual((hits[0].id, len(hits)), ("whale", 4))
            self.assertIsNotNone(hits[0].vector_score)
            self.assertIsNotNone(hits[0].text_score)
            self.assertIsNone(next(h for h in hits if h.id == "plain").text_score)
            land = db.search_hybrid([1, 0, 0], "whale", k=4, where={"kind": "land"})
            self.assertEqual({h.id for h in land}, {"plain", "cat"})
            text = HybridConfig(FusionType.LINEAR, vector_weight=0.0, text_weight=1.0)
            self.assertEqual(db.search_hybrid([0, 0, 1], "ship", k=1, config=text)[0].id, "ship")
            searcher = HybridSearcher(db)
            self.assertEqual(searcher.search([1, 0, 0], "whale", 1)[0].vector_index, 0)
            searcher.close()


if __name__ == "__main__":
    unittest.main()
