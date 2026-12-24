import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:
    np = None

from gigavector import (
    Database,
    DistanceType,
    IndexType,
    ReplicationManager,
    ReplicationConfig,
    Vector,
)
from gigavector.dashboard.backend.server import DashboardServer


class TestAPI(unittest.TestCase):
    def test_dashboard_server_wait_raises_when_not_running(self):
        server = DashboardServer(object(), port=0)

        with self.assertRaisesRegex(RuntimeError, "Server is not running"):
            server.wait()

    def test_dashboard_server_wait_joins_thread(self):
        server = DashboardServer(object(), port=0)
        server._thread = mock.Mock()

        server.wait()

        server._thread.join.assert_called_once_with()

    def test_dashboard_server_wait_stops_on_keyboard_interrupt(self):
        server = DashboardServer(object(), port=0)
        server._thread = mock.Mock()
        server._thread.join.side_effect = KeyboardInterrupt

        with mock.patch.object(server, "stop") as stop:
            with self.assertRaises(KeyboardInterrupt):
                server.wait()

        stop.assert_called_once_with()

    def test_dashboard_server_recovers_from_stale_thread_state(self):
        server = DashboardServer(object(), port=0)
        stale_thread = mock.Mock()
        stale_thread.is_alive.return_value = False
        stale_httpd = mock.Mock()
        new_httpd = mock.Mock()
        new_thread = mock.Mock()

        server._httpd = stale_httpd
        server._thread = stale_thread

        self.assertFalse(server.is_running())

        with mock.patch(
            "gigavector.dashboard.backend.server._DashboardHTTPServer", return_value=new_httpd
        ) as httpd_cls, mock.patch(
            "gigavector.dashboard.backend.server.threading.Thread", return_value=new_thread
        ) as thread_cls:
            server.start()

        stale_httpd.server_close.assert_called_once_with()
        httpd_cls.assert_called_once_with(server._db, (server._host, server._port))
        thread_cls.assert_called_once_with(target=new_httpd.serve_forever, daemon=True)
        new_thread.start.assert_called_once_with()
        self.assertIs(server._httpd, new_httpd)
        self.assertIs(server._thread, new_thread)

    def test_dashboard_server_start_raises_when_thread_alive(self):
        server = DashboardServer(object(), port=0)
        server._httpd = mock.Mock()
        server._thread = mock.Mock()
        server._thread.is_alive.return_value = True

        with self.assertRaisesRegex(RuntimeError, "Server is already running"):
            server.start()

    def test_basic_add_search(self):
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            with Database.open(db_path, dimension=3, index=IndexType.KDTREE) as db:
                db.add_vector([1.0, 2.0, 3.0])
                hits = db.search([1.0, 2.0, 3.0], k=1, distance=DistanceType.EUCLIDEAN)
                self.assertEqual(len(hits), 1)
                self.assertAlmostEqual(hits[0].distance, 0.0)

    def test_multi_metadata_and_wal_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "db.bin")
            with Database.open(db_path, dimension=2, index=IndexType.KDTREE) as db:
                db.add_vector(
                    [0.1, 0.2], metadata={"tag": "a", "owner": "b", "source": "demo"}
                )
                db.save(db_path)

            with Database.open(db_path, dimension=2, index=IndexType.KDTREE) as db:
                hits = db.search([0.1, 0.2], k=1, distance=DistanceType.EUCLIDEAN)
                self.assertEqual(len(hits), 1)

    def test_filtered_search(self):
        with Database.open(None, dimension=2, index=IndexType.KDTREE) as db:
            db.add_vector([0.0, 1.0], metadata={"color": "red"})
            db.add_vector([0.0, 2.0], metadata={"color": "blue"})
            hits = db.search(
                [0.0, 1.1],
                k=2,
                distance=DistanceType.EUCLIDEAN,
                filter_metadata=("color", "red"),
            )
            self.assertEqual(len(hits), 1)

    def test_batch_search(self):
        with Database.open(None, dimension=2, index=IndexType.KDTREE) as db:
            db.add_vector([0.0, 0.0])
            db.add_vector([1.0, 1.0])
            queries = [[0.0, 0.1], [1.0, 1.1]]
            results = db.search_batch(queries, k=1, distance=DistanceType.EUCLIDEAN)
            self.assertEqual(len(results), 2)
            self.assertEqual(len(results[0]), 1)
            self.assertAlmostEqual(results[0][0].distance, 0.1, places=3)
            self.assertAlmostEqual(results[1][0].distance, 0.1, places=3)

    def test_hits_are_plain_values(self):
        rows = [[float(i), 0.5, -1.25] for i in range(6)]
        with Database.open(None, dimension=3, index=IndexType.FLAT) as db:
            for i, row in enumerate(rows):
                db.add_vector(row, metadata={"n": i, "text": "é" * 400 * i} if i != 2 else None, id=f"r{i}")
            db.add_vector([90.0, 0.5, -1.25], metadata={"raw": b"\xff", "ok": "yes"})
            self.assertEqual(db.search([90.0, 0.5, -1.25], 1)[0].vector.metadata, {"ok": "yes"})
            single = [db.search(q, 3) for q in rows]
            batch = db.search_batch(rows, 3)
        self.assertEqual(batch, single)
        for i, hits in enumerate(single):
            self.assertEqual((len(hits), hits[0].id, hits[0].point_id, hits[0].distance), (3, i, f"r{i}", 0.0))
        self.assertEqual(single[5][0].vector.metadata, {"n": "5", "text": "é" * 2000, "chunk_id": "r5"})
        self.assertEqual(single[2][0].vector.metadata, {"chunk_id": "r2"})
        copy = pickle.loads(pickle.dumps(batch[4][0]))
        self.assertEqual(copy.vector, Vector(rows[4], dict(batch[4][0].vector.metadata)))
        self.assertIsInstance(copy.vector.data, list)
        self.assertIs(copy.vector.data, copy.vector.data)
        self.assertFalse(hasattr(copy.vector, "nothing"))

    @unittest.skipIf(np is None, "numpy not installed")
    def test_numpy_queries_and_training(self):
        rng = np.random.default_rng(3)
        rows = rng.random((300, 8), dtype=np.float32)
        with Database.open(None, dimension=8, index=IndexType.IVFFLAT) as db:
            db.train_ivfflat(rows.astype(np.float64))
            db.add_vectors(rows)
            self.assertEqual(db.search_batch(rows[:20], 5), db.search_batch(rows[:20].tolist(), 5))
            self.assertEqual(db.search_with_params(rows[3], 5), db.search_with_params(rows[3].tolist(), 5))
            self.assertEqual(db.search_batch(rows[:0], 5), [])
            for bad in (rows[:4, :7], [rows[0], rows[1][:5]]):
                with self.assertRaises(ValueError):
                    db.search_batch(bad, 5)
            with self.assertRaises(ValueError):
                db.train_ivfflat(rows[:, :7])

    def test_index_type_smoke(self):
        dim = 8
        vec = [0.5] * dim
        dataset = [
            [0.5] * dim,
            [0.6] * dim,
            [0.4] * dim,
            [0.5 if i % 2 == 0 else 0.6 for i in range(dim)],
        ]
        for index in (IndexType.KDTREE, IndexType.HNSW, IndexType.IVFPQ):
            try:
                db = Database.open(None, dimension=dim, index=index)
            except RuntimeError:
                self.skipTest(f"{index} not available")
                continue
            with db:
                try:
                    if index == IndexType.IVFPQ:
                        train = [
                            [(i % 10) / 10.0 for _ in range(dim)] for i in range(256)
                        ]
                        db.train_ivfpq(train)
                    for v in dataset:
                        db.add_vector(v)
                except RuntimeError:
                    self.skipTest(f"{index} setup failed (likely unsupported build)")
                    continue
                hits = db.search(vec, k=1, distance=DistanceType.EUCLIDEAN)
                self.assertEqual(len(hits), 1)
                self.assertLess(hits[0].distance, 0.25)

    def test_replication_leader_append_wal(self):
        with Database.open(None, dimension=4, index=IndexType.FLAT) as db:
            with Database.open(None, dimension=4, index=IndexType.FLAT) as follower_db:
                config = ReplicationConfig(node_id="test-node")
                mgr = ReplicationManager(db, config)
                with mgr:
                    mgr.add_follower("follower-1", "127.0.0.1:9100")
                    mgr.register_follower_db("follower-1", follower_db)
                    mgr.leader_append_wal(5, 100)
                    mgr.sync_commit(2000)

    def test_open_auto_picks_an_index(self):
        with Database.open_auto(None, dimension=4) as db:
            db.add_vector([1.0, 0.0, 0.0, 0.0])
            self.assertEqual(db.search([1.0, 0.0, 0.0, 0.0], k=1)[0].distance, 0.0)

    def test_finalizer_inside_the_cffi_lock_does_not_deadlock(self):
        """The garbage collector may finalize an object while cffi holds its lock to parse a type."""
        code = (
            "from gigavector import GraphDB\n"
            "from gigavector._ffi import ffi\n"
            "g = GraphDB()\n"
            "with ffi._lock:\n"
            "    del g\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
