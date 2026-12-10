import math
import unittest

from gigavector import Database, IndexType, DistanceType


class TestBatchInsert(unittest.TestCase):
    def test_per_item_status_and_indices(self):
        with Database.open(None, dimension=2, index=IndexType.KDTREE) as db:
            results = db.add_vectors_batch(
                [[1.0, 2.0], [1.0], [math.nan, 0.0], [3.0, 4.0]],
                metadata=[{"tag": "a"}, None, None, {"tag": "b", "owner": "x"}],
            )
            self.assertEqual(len(results), 4)
            self.assertEqual(results[0], (0, 0))
            self.assertEqual(results[1], (None, -1))
            self.assertEqual(results[2], (None, -2))
            self.assertEqual(results[3], (1, 0))
            self.assertEqual(db.count, 2)

            hits = db.search([3.0, 4.0], k=1, distance=DistanceType.EUCLIDEAN)
            self.assertEqual(len(hits), 1)
            self.assertAlmostEqual(hits[0].distance, 0.0)
            self.assertEqual(hits[0].vector.metadata.get("tag"), "b")
            self.assertEqual(hits[0].vector.metadata.get("owner"), "x")

    def test_empty_batch_and_metadata_length_mismatch(self):
        with Database.open(None, dimension=2, index=IndexType.KDTREE) as db:
            self.assertEqual(db.add_vectors_batch([]), [])
            with self.assertRaises(ValueError):
                db.add_vectors_batch([[1.0, 2.0]], metadata=[])

    def test_hnsw_batch_spans_chunks_and_is_searchable(self):
        n = 600
        vectors = [[float(i), float(i % 7), float(i % 13), 1.0] for i in range(n)]
        with Database.open(None, dimension=4, index=IndexType.HNSW) as db:
            results = db.add_vectors_batch(vectors)
            self.assertEqual([status for _, status in results], [0] * n)
            self.assertEqual([idx for idx, _ in results], list(range(n)))
            self.assertEqual(db.count, n)
            for probe in (0, 255, 256, 599):
                hits = db.search(vectors[probe], k=1, distance=DistanceType.EUCLIDEAN)
                self.assertEqual(len(hits), 1)
                self.assertAlmostEqual(hits[0].distance, 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
