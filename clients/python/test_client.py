"""Tests of the REST client against a running gvserver (GV_URL, GV_API_KEY)."""

import array
import json
import os
import socket
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gigavector import _pack, Distance, GigaVector, GigaVectorError


@unittest.skipUnless(os.environ.get("GV_URL"), "GV_URL not set")
class ClientTest(unittest.TestCase):
    def setUp(self):
        self.main = GigaVector(os.environ["GV_URL"], os.environ.get("GV_API_KEY"))
        self.main.create_collection("py", 4, index="flat", text_field="body")
        self.addCleanup(self.main.drop_collection, "py")
        self.docs = self.main.collection("py")
        self.docs.upsert([
            {"id": "a/b?c d#%e", "data": [1, 0, 0, 0], "metadata": {"body": "red fox", "n": 1}},
            {"id": "b", "data": [0, 1, 0, 0], "metadata": {"body": "blue whale", "n": 2}},
            {"id": "c", "data": [0, 0, 1, 0], "metadata": {"body": "red whale", "n": 3}}])

    def test_collection_metric(self):
        made = self.main.create_collection("pym", 4, metric=Distance.COSINE)
        self.addCleanup(self.main.drop_collection, "pym")
        self.assertEqual(made["metric"], Distance.COSINE)
        docs = self.main.collection("pym")
        docs.upsert([{"id": "far", "data": [9, 9, 0, 0]}, {"id": "near", "data": [1, 0, 0, 0]}])
        self.assertEqual(docs.search([1, 1, 0, 0], 1)[0]["id"], "far")

    def test_rows_by_id(self):
        odd = "a/b?c d#%e"
        self.assertEqual(self.docs.get(odd)["data"], [1, 0, 0, 0])
        with self.assertRaises(GigaVectorError) as e:
            self.main.get(odd)
        self.assertEqual(e.exception.status, 404)
        self.docs.update(odd, metadata={"n": 9})
        self.assertEqual(self.docs.search([1, 0, 0, 0], 1)[0]["metadata"]["n"], "9")
        with self.assertRaises(GigaVectorError) as e:
            self.docs.add_vector([1, 1, 1, 1], id="b")
        self.assertEqual(e.exception.status, 409)
        self.assertEqual(self.docs.delete(["b", "zz"]), {"deleted": 1, "missing": ["zz"]})
        self.assertEqual(self.docs.delete(filter={"n": "3"})["deleted"], 1)
        self.assertEqual(self.docs.fetch([odd, "c"])["missing"], ["c"])

    def test_packed_vectors(self):
        packed = GigaVector(self.main.base_url, self.main.api_key, packed=True).collection("py")
        packed.upsert([{"id": "p", "data": [0.5, -2, 0, 3], "metadata": {"body": "x"}}])
        packed.add([{"id": "q", "data": (9, 9, 9, 9)}])
        packed.add_vector(array.array("f", [7, 7, 7, 7]), id="r")
        packed.update("q", [8, 8, 8, 8])
        self.assertEqual(self.docs.get("p")["data"], [0.5, -2, 0, 3])
        self.assertEqual(packed.search([8, 8, 8, 8], 1)[0]["id"], "q")
        self.assertEqual([h[0]["id"] for h in packed.search_batch([[7, 7, 7, 7], [0.5, -2, 0, 3]], 1,
                                                                  include_metadata=True)], ["r", "p"])
        self.assertEqual(packed.search_hybrid([1, 0, 0, 0], "fox", 1)[0]["id"], "a/b?c d#%e")
        for bad in ([1, 2, 3], [1, 2, 3, float("nan")], [1, 2, 3, 1e300]):
            with self.assertRaises(GigaVectorError) as e:
                packed.search(bad, 1)
            self.assertEqual(e.exception.status, 400)
        self.assertEqual(_pack(b"\1\2"), _pack([1, 2]))
        with self.assertRaises(ValueError):
            _pack(memoryview(bytes(4)).cast("B", (2, 2)))

    def test_searches(self):
        hits = self.docs.search([1, 0, 0, 0], 3, filter='n == "2"')
        self.assertEqual([h["id"] for h in hits], ["b"])
        self.assertEqual(self.docs.search_batch([[1, 0, 0, 0], [0, 1, 0, 0]], 1)[1][0]["id"], "b")
        self.assertEqual({h["id"] for h in self.docs.search_text("whale")}, {"b", "c"})
        self.assertIn("<em>whale</em>", self.docs.search_text("whlae", 1, fuzzy=1, highlight=True)[0]["highlight"])
        self.assertEqual(self.docs.search_hybrid([0, 0, 1, 0], "whale", 1)[0]["id"], "c")
        self.assertEqual(self.docs.sql("SELECT * FROM t WHERE n = 3")["row_count"], 1)

    def test_listing_and_collections(self):
        self.assertEqual({r["id"] for r in self.docs.scroll(limit=2)}, {"a/b?c d#%e", "b", "c"})
        self.assertIn("py", [c["name"] for c in self.main.list_collections()])
        self.assertEqual(self.main.describe_collection("py")["vector_count"], 3)
        with self.assertRaises(GigaVectorError) as e:
            self.main.collection("nope").stats()
        self.assertEqual(e.exception.status, 404)


class _Echo(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 0.3

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.server.connections += 1

    def do_GET(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.requests += 1
        if self.path == "/old/health":
            self.send_response(302)
            self.send_header("Location", "/health")
            body = b""
        elif self.path == "/moved/vectors":
            self.send_response(307)
            self.send_header("Location", "/vectors")
            body = b""
        elif self.path == "/health":
            self.send_response(200)
            body = json.dumps({"key": self.headers.get("X-API-Key")}).encode()
        elif self.path == "/stats":
            self.close_connection = True
            return
        else:
            self.send_response(409)
            body = b'{"error": "taken", "message": "no"}'
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_POST = do_GET


class ConnectionTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
        self.server.daemon_threads = True
        self.server.connections = self.server.requests = 0
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.client = GigaVector(self.url, "k")
        self.addCleanup(self.client.close)

    def test_one_connection_serves_many_requests(self):
        for _ in range(5):
            self.assertEqual(self.client.health(), {"key": "k"})
            with self.assertRaises(GigaVectorError) as e:
                self.client.collection("c").add_vector([1.0])
            self.assertEqual((e.exception.status, e.exception.code), (409, "taken"))
        self.assertEqual((self.server.connections, self.server.requests), (1, 10))

    def test_a_closed_idle_connection_is_replaced(self):
        self.client.health()
        time.sleep(0.6)
        with self.assertRaises(GigaVectorError):
            self.client.add_vector([1.0])
        self.assertEqual((self.server.connections, self.server.requests), (2, 2))

    def test_threads_get_their_own_connection(self):
        def work():
            for _ in range(20):
                self.assertEqual(self.client.health(), {"key": "k"})
        threads = [threading.Thread(target=work) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(self.server.requests, 120)
        self.assertLessEqual(self.server.connections, 6)

    def test_redirects_and_failures(self):
        self.assertEqual(GigaVector(self.url + "/old", "k").health(), {"key": "k"})
        with self.assertRaises(GigaVectorError) as e:
            GigaVector(self.url + "/moved", "k").add_vector([1.0])
        self.assertEqual(e.exception.status, 307)
        with self.assertRaises(ConnectionError):
            self.client.stats()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            with self.assertRaises(urllib.error.URLError):
                GigaVector(f"http://127.0.0.1:{s.getsockname()[1]}").health()


if __name__ == "__main__":
    unittest.main()
