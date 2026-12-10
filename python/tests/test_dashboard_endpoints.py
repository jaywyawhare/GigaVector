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


if __name__ == "__main__":
    unittest.main()
