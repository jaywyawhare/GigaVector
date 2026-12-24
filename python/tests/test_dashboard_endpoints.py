"""End-to-end checks of the dashboard HTTP API against a real database."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
import urllib.error
import urllib.request

from gigavector import Database, IndexType
from gigavector.dashboard.backend.server import DashboardServer

DIM = 8
CATEGORIES = ("docs", "code", "images", "audio")


class DashboardEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db = Database.open(None, dimension=DIM, index=IndexType.HNSW)
        rng = random.Random(5)
        for i in range(400):
            cls.db.add_vector([rng.random() for _ in range(DIM)],
                              metadata={"category": CATEGORIES[i % 4]})
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = DashboardServer(cls.db, host="127.0.0.1", port=0, data_dir=cls.tmp.name,
                                     max_body_bytes=1 << 20)
        cls.server.start()
        host, port = cls.server._httpd.server_address[:2]
        cls.base = f"http://{host}:{port}"
        cls.token = cls.server.token

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.stop()
        cls.db.close()
        cls.tmp.cleanup()

    def call(self, path: str, body: dict | None = None, token: str | None = None,
             headers: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode() if body is not None else None
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        tok = self.token if token is None else token
        if tok:
            hdrs["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(self.base + path, data, hdrs)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_cluster_info_reports_standalone_without_crashing(self) -> None:
        status, info = self.call("/api/cluster/info")
        self.assertEqual(status, 200)
        self.assertEqual(info["mode"], "standalone")
        self.assertTrue(info["healthy"])
        self.assertEqual(info["active_nodes"], 1)
        self.assertEqual(info["total_vectors"], 400)

    def test_filtered_search_fills_k_and_reports_index(self) -> None:
        status, res = self.call("/search", {"query": [0.5] * DIM, "k": 10,
                                            "filter": {"key": "category", "value": "docs"}})
        self.assertEqual(status, 200)
        self.assertEqual(res["count"], 10)
        for hit in res["results"]:
            self.assertEqual(hit["metadata"]["category"], "docs")
            self.assertIsInstance(hit["index"], int)
            self.assertEqual(hit["index"] % 4, 0)

    def test_range_search_returns_vectors(self) -> None:
        status, res = self.call("/search/range", {"query": [0.5] * DIM, "radius": 10.0, "max_results": 5})
        self.assertEqual(status, 200)
        self.assertGreater(res["count"], 0)
        self.assertIn("data", res["results"][0])
        self.assertIsInstance(res["results"][0]["index"], int)

    def test_graph_all_lists_nodes_from_id_one(self) -> None:
        ids = [self.call("/api/graph/node", {"label": name})[1]["id"] for name in ("a", "b", "c")]
        self.call("/api/graph/edge", {"source": ids[0], "target": ids[1], "label": "knows"})
        status, graph = self.call("/api/graph/all")
        self.assertEqual(status, 200)
        listed = {n["id"] for n in graph["nodes"]}
        self.assertTrue(set(ids) <= listed)
        self.assertTrue(any((e["source"], e["target"], e["label"]) == (ids[0], ids[1], "knows")
                            for e in graph["edges"]))

    def test_duplicate_namespace_is_a_conflict(self) -> None:
        self.assertEqual(self.call("/api/namespaces", {"name": "dup", "dimension": 4})[0], 201)
        status, err = self.call("/api/namespaces", {"name": "dup", "dimension": 4})
        self.assertEqual(status, 409)
        self.assertIn("already exists", err["message"])

    def call_method(self, method: str, path: str) -> tuple[int, dict]:
        req = urllib.request.Request(self.base + path, method=method,
                                     headers={"Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_deleted_vector_leaves_counts_and_listing(self) -> None:
        self.assertEqual(self.call("/vectors", {"data": [0.1] * DIM})[0], 201)
        before = self.call("/stats")[1]["total_vectors"]
        victim = self.db.count - 1
        self.assertEqual(self.call_method("DELETE", f"/vectors/{victim}")[0], 200)
        self.assertEqual(self.call("/stats")[1]["total_vectors"], before - 1)
        page = self.call(f"/vectors/scroll?offset={victim - 5}&limit=20")[1]
        self.assertNotIn(victim, [v["index"] for v in page["vectors"]])
        self.assertEqual(page["live"], before - 1)
        self.assertEqual(self.call(f"/vectors/{victim}")[0], 404)

    def test_bad_input_is_400_not_500(self) -> None:
        self.assertEqual(self.call("/search", {"query": [1.0, 2.0], "k": 3})[0], 400)
        self.assertEqual(self.call("/vectors", {"data": [1.0, 2.0, 3.0]})[0], 400)

    def test_missing_backup_file_is_404(self) -> None:
        status, err = self.call("/api/backups/header?path=nonexistent/backup.gvb")
        self.assertEqual(status, 404)
        self.assertIn("No backup file", err["message"])

    def test_api_requires_token(self) -> None:
        self.assertEqual(self.call("/stats", token="")[0], 401)
        self.assertEqual(self.call("/stats", token="wrong")[0], 401)
        self.assertEqual(self.call("/search", {"query": [0.5] * DIM, "k": 1}, token="")[0], 401)
        self.assertEqual(self.call("/api/semantic-search", {"text": "x"}, token="")[0], 401)
        self.assertEqual(self.call("/stats")[0], 200)

    def test_public_health_is_minimal(self) -> None:
        status, info = self.call("/health", token="")
        self.assertEqual(status, 200)
        self.assertEqual(info, {"status": "healthy"})
        self.assertIn("vector_count", self.call("/health")[1])

    def test_paths_are_confined_to_data_dir(self) -> None:
        for path in ("/etc/passwd", "../escape.gvb", "/tmp/x.gvb"):
            self.assertEqual(self.call("/api/backups", {"path": path})[0], 403, path)
            self.assertEqual(self.call("/api/backups/restore", {"path": path})[0], 403, path)
            self.assertEqual(self.call("/save", {"path": path})[0], 403, path)
        self.assertEqual(self.call("/api/backups/header?path=/etc/passwd")[0], 403)

    def test_oversized_body_is_rejected(self) -> None:
        import socket
        host, port = self.base.split("//")[1].rsplit(":", 1)
        with socket.create_connection((host, int(port)), timeout=10) as sock:
            sock.sendall((f"POST /vectors HTTP/1.1\r\nHost: x\r\n"
                          f"Authorization: Bearer {self.token}\r\n"
                          f"Content-Type: application/json\r\n"
                          f"Content-Length: {10 << 20}\r\n\r\n").encode())
            head = sock.recv(4096).decode(errors="replace")
        self.assertIn(" 413 ", head.splitlines()[0])

    def test_no_wildcard_cors(self) -> None:
        req = urllib.request.Request(self.base + "/health", headers={"Origin": "https://evil.example"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertIsNone(resp.headers.get("Access-Control-Allow-Origin"))

    def test_slow_client_does_not_block_others(self) -> None:
        import socket
        host, port = self.base.rsplit(":", 1)
        idle = socket.create_connection((host.split("//")[1], int(port)))
        try:
            status, _ = self.call("/health")
            self.assertEqual(status, 200)
        finally:
            idle.close()


class DashboardRestoreTests(unittest.TestCase):
    def test_sql_after_repeated_restores_uses_live_db(self) -> None:
        import os
        import tempfile
        db = Database.open(None, dimension=4, index=IndexType.FLAT)
        for i in range(6):
            db.add_vector([float(i), 0.0, 0.0, 1.0], metadata={"category": CATEGORIES[i % 4]})
        tmpdir = tempfile.TemporaryDirectory()
        server = DashboardServer(db, host="127.0.0.1", port=0, data_dir=tmpdir.name)
        server.start()
        httpd = server._httpd
        host, port = httpd.server_address[:2]
        call = DashboardEndpointTests.call
        self.base = f"http://{host}:{port}"
        self.token = server.token
        try:
            with tmpdir as tmp:
                for round_ in range(3):
                    path = os.path.join(tmp, f"b{round_}.gvb")
                    self.assertEqual(call(self, "/api/backups", {"path": path})[0], 200)
                    self.assertEqual(call(self, "/api/sql/execute",
                                          {"query": "SELECT * FROM vectors LIMIT 2"})[0], 200)
                    status, res = call(self, "/api/backups/restore", {"path": path})
                    self.assertEqual(status, 200)
                    self.assertEqual(res["vector_count"], 6)
                status, _ = call(self, "/api/sql/execute", {"query": "SELECT * FROM vectors LIMIT 2"})
                self.assertEqual(status, 200)
        finally:
            server.stop()
            httpd.db.close()


class DashboardDefaultsTests(unittest.TestCase):
    def test_binds_loopback_and_generates_token(self) -> None:
        server = DashboardServer(object(), port=0)
        self.assertEqual(server._host, "127.0.0.1")
        self.assertGreaterEqual(len(server.token), 32)
        self.assertIn("#token=", server.login_url)

    def test_refuses_unauthenticated_public_bind(self) -> None:
        with self.assertRaises(ValueError):
            DashboardServer(object(), host="0.0.0.0", port=0, auth_token="")


class DashboardDataTests(unittest.TestCase):
    """Snapshots, collections and imports keep every row, id and metadata pair where it belongs."""

    call = DashboardEndpointTests.call
    call_method = DashboardEndpointTests.call_method

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "db")
        self.db = Database.open(self.path, 2, IndexType.HNSW)
        self.addCleanup(self.db.close)
        self.server = DashboardServer(self.db, host="127.0.0.1", port=0, data_dir=os.path.join(self.tmp.name, "data"),
                                      auth_token="t")
        self.server.start()
        self.addCleanup(self.server.stop)
        self.base = "http://%s:%d" % self.server._httpd.server_address[:2]
        self.token = "t"

    def test_snapshot_keeps_everything_and_restore_replaces(self) -> None:
        rows = 10_500
        self.db.add_vectors([[i, 1] for i in range(rows)], ids=[f"r{i}" for i in range(rows)],
                            metadata={"n": list(range(rows))})
        status, made = self.call("/api/snapshots", {"label": "before"})
        self.assertEqual((status, made["vector_count"]), (201, rows))
        self.db.upsert("r5", [0, 0], {"n": "changed"})
        self.db.add_vector([9, 9], id="later")
        status, done = self.call(f"/api/snapshots/{made['snapshot_id']}/restore", {})
        self.assertEqual((status, done["vectors_restored"]), (200, rows))
        self.assertEqual(self.db.live_count, rows)
        self.assertEqual(self.db.get("r5").metadata, {"n": "5", "chunk_id": "r5"})
        self.assertEqual(self.db.get("r10499").vector, [10499.0, 1.0])
        self.assertIsNone(self.db.get("later"))
        listed = self.call("/api/snapshots")[1]["snapshots"]
        self.assertEqual([(s["label"], s["snapshot_id"]) for s in listed], [("before", made["snapshot_id"])])
        self.server.stop()
        self.db.close()
        with Database.open(self.path, 2, IndexType.HNSW) as db:
            self.assertEqual((db.live_count, db.get("r5").metadata["n"]), (rows, "5"))

    def test_backup_restore_stays_in_the_open_file(self) -> None:
        self.db.add_vector([1, 1], id="kept")
        self.assertEqual(self.call("/api/backups", {"path": "b.gvb"})[0], 200)
        self.db.upsert("kept", [2, 2])
        self.assertEqual(self.call("/api/backups/restore", {"path": "b.gvb"})[1]["vector_count"], 1)
        self.server.stop()
        self.db.close()
        with Database.open(self.path, 2, IndexType.HNSW) as db:
            self.assertEqual(db.get("kept").vector, [1.0, 1.0])

    def test_snapshot_delete_and_absent(self) -> None:
        sid = self.call("/api/snapshots", {})[1]["snapshot_id"]
        self.assertEqual(self.call_method("DELETE", f"/api/snapshots/{sid}")[0], 200)
        self.assertEqual(self.call_method("DELETE", f"/api/snapshots/{sid}")[0], 404)
        self.assertEqual(self.call(f"/api/snapshots/{sid}/restore", {})[0], 404)
        self.assertEqual(self.call("/api/snapshots")[1]["count"], 0)

    def test_unknown_collection_never_reaches_the_main_database(self) -> None:
        header = {"X-Collection": "typo"}
        for path, body in (("/vectors", {"data": [1, 2]}), ("/search", {"query": [1, 2]}), ("/stats", None),
                           ("/api/import", {"vectors": [[1, 2]]}), ("/api/snapshots", {})):
            status, err = self.call(path, body, headers=header)
            self.assertEqual((status, err["error"]), (404, "collection_not_found"), path)
        self.assertEqual(self.db.count, 0)
        self.assertEqual(self.call("/api/collections", headers=header)[0], 200)

    def test_collection_requests_stay_in_the_collection(self) -> None:
        self.db.add_vector([5, 5], {"where": "main"})
        self.assertEqual(self.call("/api/collections", {"name": "c", "dimension": 2, "index_type": "HNSW",
                                                        "max_vectors": 2})[0], 201)
        header = {"X-Collection": "c"}
        status, res = self.call("/vectors", {"data": [1, 0], "metadata": {"k": "v"}, "id": "x"}, headers=header)
        self.assertEqual((status, res["index"]), (201, 0))
        hit = self.call("/search", {"query": [1, 0], "k": 5, "filter": {"key": "k", "value": "v"}},
                        headers=header)[1]["results"]
        self.assertEqual([(h["id"], h["metadata"]["k"]) for h in hit], [("x", "v")])
        self.assertEqual(self.call("/stats", headers=header)[1]["total_vectors"], 1)
        self.assertEqual(self.call("/vectors/scroll", headers=header)[1]["vectors"][0]["id"], "x")
        status, err = self.call("/api/sql/execute", {"query": "SELECT * FROM vectors"}, headers=header)
        self.assertEqual((status, err["error"]), (400, "main_database_only"))
        self.assertEqual(self.call("/vectors", {"data": [1, 1]}, headers=header)[0], 201)
        self.assertGreaterEqual(self.call("/vectors", {"data": [2, 2]}, headers=header)[0], 400)
        self.assertEqual(self.db.count, 1)

    def test_import_keeps_metadata_and_ids_and_reports_refusals(self) -> None:
        status, res = self.call("/api/import", {"vectors": [
            {"data": [1, 0], "metadata": {"n": 7}, "id": "a"}, [0, 1], {"data": [1]}, {"nope": 1},
            {"data": [3, 3], "id": "a"}]})
        self.assertEqual((status, res["inserted"], res["errors"], res["total"]), (200, 2, 3, 5))
        self.assertEqual(sorted(r["row"] for r in res["rejected"]), [2, 3, 4])
        self.assertEqual(self.db.get("a").metadata, {"n": "7", "chunk_id": "a"})

    def test_rules_that_were_never_enforced_are_gone(self) -> None:
        for path in ("/api/rbac/roles", "/api/rbac/rules", "/api/rbac/assign", "/api/quotas"):
            self.assertEqual(self.call(path, {"name": "x", "tenant_id": "x"})[0], 404)


if __name__ == "__main__":
    unittest.main()
