"""Query result cache - exercises the gv_cache_* CFFI bindings."""

from __future__ import annotations

import unittest

from gigavector import Cache, CacheConfig


class TestCache(unittest.TestCase):
    def test_store_then_lookup(self) -> None:
        cache = Cache()
        query = [1.0, 0.0, 0.0, 0.0]
        self.assertIsNone(cache.lookup(query, k=2))
        self.assertTrue(cache.store(query, 2, [3, 5], [0.25, 0.5], cache.generation()))
        self.assertEqual(cache.lookup(query, k=2), ([3, 5], [0.25, 0.5]))
        cache.close()

    def test_result_from_before_a_mutation_is_not_cached(self) -> None:
        cache = Cache()
        query = [0.0, 1.0, 0.0, 0.0]
        before = cache.generation()
        cache.notify_mutation()
        self.assertFalse(cache.store(query, 1, [9], [0.1], before))
        self.assertIsNone(cache.lookup(query, k=1))
        cache.close()

    def test_invalidate_on_every_mutation(self) -> None:
        cache = Cache(CacheConfig(invalidate_after_mutations=1))
        query = [0.0, 0.0, 1.0, 0.0]
        cache.store(query, 1, [4], [0.2], cache.generation())
        self.assertIsNotNone(cache.lookup(query, k=1))
        cache.notify_mutation()
        self.assertIsNone(cache.lookup(query, k=1))
        cache.close()

    def test_mismatched_lengths_rejected(self) -> None:
        cache = Cache()
        with self.assertRaises(ValueError):
            cache.store([1.0], 1, [1, 2], [0.1], cache.generation())
        cache.close()


if __name__ == "__main__":
    unittest.main()
