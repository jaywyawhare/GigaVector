from __future__ import annotations

import asyncio
import unittest

from gigavector import Database, DistanceType, IndexType, Benchmark, BenchmarkResult
from gigavector.async_api import AsyncDatabase
from gigavector.pool import DatabasePool


def run(coro):
    return asyncio.run(coro)


class TestAsyncDatabase(unittest.TestCase):
    def test_open_close(self):
        async def _():
            db = await AsyncDatabase.async_open(None, dimension=3, index=IndexType.FLAT)
            await db.aclose()
        run(_())

    def test_context_manager(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=3, index=IndexType.FLAT) as db:
                self.assertIsInstance(db, AsyncDatabase)
        run(_())

    def test_add_and_search(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=3, index=IndexType.FLAT) as db:
                await db.add_vector([1.0, 2.0, 3.0])
                hits = await db.search([1.0, 2.0, 3.0], k=1, distance=DistanceType.EUCLIDEAN)
                self.assertEqual(len(hits), 1)
                self.assertAlmostEqual(hits[0].distance, 0.0, places=4)
        run(_())

    def test_add_vectors(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vectors([[1.0, 0.0], [0.0, 1.0]])
                self.assertEqual(await db.count(), 2)
        run(_())

    def test_count(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                self.assertEqual(await db.count(), 0)
                await db.add_vector([1.0, 2.0])
                self.assertEqual(await db.count(), 1)
        run(_())

    def test_delete_vector(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vector([1.0, 2.0])
                await db.delete_vector(0)
        run(_())

    def test_update_vector(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vector([1.0, 2.0])
                await db.update_vector(0, [3.0, 4.0])
        run(_())

    def test_update_metadata(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vector([1.0, 2.0], metadata={"k": "v"})
                await db.update_metadata(0, {"k": "updated"})
        run(_())

    def test_get_stats(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                stats = await db.get_stats()
                self.assertIsNotNone(stats)
        run(_())

    def test_health_check(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                rc = await db.health_check()
                self.assertEqual(rc, 0)
        run(_())

    def test_scroll(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vector([1.0, 2.0])
                entries = await db.scroll(offset=0, limit=10)
                self.assertEqual(len(entries), 1)
        run(_())

    def test_range_search(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vector([0.0, 0.0])
                await db.add_vector([10.0, 10.0])
                hits = await db.range_search([0.0, 0.0], radius=1.0)
                self.assertEqual(len(hits), 1)
        run(_())

    def test_search_batch(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vector([1.0, 0.0])
                await db.add_vector([0.0, 1.0])
                results = await db.search_batch([[1.0, 0.0], [0.0, 1.0]], k=1)
                self.assertEqual(len(results), 2)
        run(_())

    def test_compact(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.compact()
        run(_())

    def test_upsert(self):
        async def _():
            async with await AsyncDatabase.async_open(None, dimension=2, index=IndexType.FLAT) as db:
                await db.add_vector([1.0, 2.0])
                await db.upsert(0, [3.0, 4.0])
        run(_())


class TestDatabasePool(unittest.TestCase):
    def test_context_manager(self):
        async def _():
            async with DatabasePool(None, dimension=2, index_type=IndexType.FLAT, size=2) as pool:
                self.assertEqual(pool.size, 2)
                self.assertEqual(pool.available, 2)
        run(_())

    def test_acquire_and_release(self):
        async def _():
            async with DatabasePool(None, dimension=2, index_type=IndexType.FLAT, size=2) as pool:
                async with pool.acquire() as db:
                    self.assertIsInstance(db, Database)
                    self.assertEqual(pool.available, 1)
                self.assertEqual(pool.available, 2)
        run(_())

    def test_multiple_acquires(self):
        async def _():
            async with DatabasePool(None, dimension=2, index_type=IndexType.FLAT, size=3) as pool:
                async with pool.acquire() as db1:
                    async with pool.acquire() as db2:
                        self.assertIs(db1, db2)
                        self.assertEqual(pool.available, 1)
        run(_())

    def test_use_db_from_pool(self):
        async def _():
            async with DatabasePool(None, dimension=2, index_type=IndexType.FLAT, size=1) as pool:
                async with pool.acquire() as db:
                    db.add_vector([1.0, 2.0])
                    hits = db.search([1.0, 2.0], k=1)
                    self.assertEqual(len(hits), 1)
        run(_())

    def test_pool_shares_one_handle_and_close_is_final(self):
        async def _():
            pool = DatabasePool(None, dimension=2, index_type=IndexType.FLAT, size=2)
            async with pool:
                async with pool.acquire() as db:
                    db.add_vector([1.0, 2.0])
                async with pool.acquire() as db:
                    self.assertEqual(db.count, 1)
            with self.assertRaises(RuntimeError):
                db.add_vector([3.0, 4.0])
        run(_())

    def test_timeout(self):
        async def _():
            async with DatabasePool(None, dimension=2, index_type=IndexType.FLAT, size=1) as pool:
                async with pool.acquire():
                    with self.assertRaises(TimeoutError):
                        async with pool.acquire(timeout=0.05):
                            pass
        run(_())


class TestBenchmark(unittest.TestCase):
    def _make_db(self):
        return Database.open(None, dimension=4, index=IndexType.FLAT)

    def test_run_insert(self):
        with self._make_db() as db:
            bench = Benchmark(db)
            vectors = [[float(i)] * 4 for i in range(30)]
            result = bench.run_insert(vectors, warmup=5)
            self.assertIsInstance(result, BenchmarkResult)
            self.assertEqual(result.operation, "insert")
            self.assertEqual(result.count, 25)
            self.assertGreater(result.qps, 0)
            self.assertGreater(result.p50_ms, 0)
            self.assertGreaterEqual(result.p99_ms, result.p95_ms)
            self.assertGreaterEqual(result.p95_ms, result.p50_ms)

    def test_run_recall(self):
        from gigavector import RecallResult

        with self._make_db() as db:
            data = [[float(i), float(i + 1), 0.0, 0.0] for i in range(40)]
            for v in data:
                db.add_vector(v)
            bench = Benchmark(db)
            queries = data[:10]
            k = 5
            # Ground truth from the exact FLAT index itself -> recall must be 1.0.
            gt = [[h.id for h in db.search(q, k)] for q in queries]
            res = bench.run_recall(queries, gt, k=k)
            self.assertIsInstance(res, RecallResult)
            self.assertEqual(res.k, k)
            self.assertEqual(res.count, 10)
            self.assertAlmostEqual(res.recall_at_k, 1.0, places=6)
            self.assertGreater(res.qps, 0)
            # Replacing one true id per query with a distinct bogus id drops recall
            # to exactly (k-1)/k.
            gt_partial = [[g[0] * 0 + 10_000_000 + i] + g[1:] for i, g in enumerate(gt)]
            res2 = bench.run_recall(queries, gt_partial, k=k)
            self.assertAlmostEqual(res2.recall_at_k, (k - 1) / k, places=6)

    def test_run_recall_length_mismatch(self):
        with self._make_db() as db:
            db.add_vector([1.0, 2.0, 3.0, 4.0])
            bench = Benchmark(db)
            with self.assertRaises(ValueError):
                bench.run_recall([[1.0, 2.0, 3.0, 4.0]], [], k=1)

    def test_run_search(self):
        with self._make_db() as db:
            for i in range(20):
                db.add_vector([float(i)] * 4)
            bench = Benchmark(db)
            queries = [[float(i)] * 4 for i in range(20)]
            result = bench.run_search(queries, k=3, warmup=5)
            self.assertEqual(result.operation, "search")
            self.assertEqual(result.count, 15)
            self.assertGreater(result.qps, 0)

    def test_run_batch_search(self):
        with self._make_db() as db:
            for i in range(20):
                db.add_vector([float(i)] * 4)
            bench = Benchmark(db)
            queries = [[float(i)] * 4 for i in range(32)]
            result = bench.run_batch_search(queries, k=3, batch_size=8)
            self.assertEqual(result.operation, "batch_search")
            self.assertEqual(result.count, 32)

    def test_report(self):
        with self._make_db() as db:
            for i in range(20):
                db.add_vector([float(i)] * 4)
            bench = Benchmark(db)
            queries = [[float(i)] * 4 for i in range(20)]
            result = bench.run_search(queries, k=1, warmup=5)
            report = bench.report(result)
            self.assertIn("search", report)
            self.assertIn("QPS", report)
            self.assertIn("p99", report)

    def test_zero_warmup(self):
        with self._make_db() as db:
            bench = Benchmark(db)
            vectors = [[1.0, 2.0, 3.0, 4.0]] * 10
            result = bench.run_insert(vectors, warmup=0)
            self.assertEqual(result.count, 10)


if __name__ == "__main__":
    unittest.main()
