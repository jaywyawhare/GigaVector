"""Tests of the REST client against a running gvserver (GV_URL, GV_API_KEY)."""

import os
import unittest

from gigavector import GigaVector, GigaVectorError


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


if __name__ == "__main__":
    unittest.main()
