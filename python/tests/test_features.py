"""Cypher, graph algorithms, the cold index, ranking pipelines, named vectors and consistency checks."""
from __future__ import annotations

import os
import tempfile
import threading
import unittest

from gigavector import (
    ColdIndex, ColdIndexConflict, ColdIndexNotFound, ConsistencyLevel, ConsistencyManager, CypherError, Database,
    DistanceType, GraphDB, IndexType, KGConfig, KnowledgeGraph, NamedVectorStore, NodeSimilarity, ObjectStore,
    Pipeline,
)


class CypherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kg = KnowledgeGraph(KGConfig(embedding_dimension=4))
        self.addCleanup(self.kg.close)
        self.ann = self.kg.add_entity("Ann", "Person")
        self.bob = self.kg.add_entity("Bob", "Person")
        self.kg.set_entity_prop(self.ann, "age", "41")
        self.kg.add_relation(self.ann, "KNOWS", self.bob)

    def test_match_returns_rows(self) -> None:
        res = self.kg.cypher("MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS who, b.name AS friend, b.age AS age")
        self.assertEqual(res.columns, ["who", "friend", "age"])
        self.assertEqual(len(res), 1)
        row = next(iter(res))
        self.assertEqual((row["who"], row["friend"]), ("Ann", "Bob"))
        self.assertFalse(row["age"])

    def test_parameters_cannot_inject(self) -> None:
        query = "MATCH (p:Person) WHERE p.name = $name RETURN p.name"
        self.assertEqual(self.kg.cypher(query, name="Ann").rows, [("Ann",)])
        self.assertEqual(self.kg.cypher(query, name="x' OR 1=1 //").rows, [])
        self.assertEqual(self.kg.cypher("MATCH (p:Person) WHERE p.age > $n RETURN p.name", n=9).rows, [("Ann",)])
        with self.assertRaises(TypeError):
            self.kg.cypher(query, name=None)

    def test_create_and_errors(self) -> None:
        made = self.kg.cypher("CREATE (c:Person {name: 'Cy'})-[:KNOWS]->(d:Person {name: 'Di'})")
        self.assertEqual((made.nodes_created, made.relationships_created), (2, 1))
        with self.assertRaises(CypherError) as ctx:
            self.kg.cypher("MATCH (a RETURN a")
        self.assertTrue(str(ctx.exception))
        self.kg.close()
        with self.assertRaises(RuntimeError):
            self.kg.cypher("MATCH (a) RETURN a")

    def test_algorithms_over_the_knowledge_graph(self) -> None:
        view = self.kg.graph
        self.assertEqual(set(view.pagerank_all()), {self.ann, self.bob})
        self.assertEqual((view.node_count, view.edge_count), (2, 1))
        self.kg.close()
        with self.assertRaises(RuntimeError):
            view.pagerank_all()


class GraphAlgorithmTests(unittest.TestCase):
    """Two triangles a-b-c and d-e-f joined by the edge c -> d."""

    def setUp(self) -> None:
        self.g = GraphDB()
        self.n = [self.g.add_node("N") for _ in range(6)]
        self.edges = [self.g.add_edge(self.n[a], self.n[b], "E", w) for a, b, w in
                      ((0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1), (4, 5, 1), (5, 3, 1), (2, 3, 1))]

    def test_centrality(self) -> None:
        a, b, c, d, e, f = self.n
        between = self.g.betweenness_centrality(directed=False)
        self.assertEqual(sorted(between, key=between.get)[-2:], sorted((c, d), key=between.get))
        self.assertEqual(self.g.betweenness_centrality(directed=False, pivots=6).keys(), between.keys())
        self.assertAlmostEqual(sum(self.g.pagerank_all().values()), 1.0, places=3)
        self.assertAlmostEqual(self.g.degree_centrality()[c], 3 / 5)
        self.assertAlmostEqual(self.g.degree_centrality("in")[c], 1 / 5)
        personal = self.g.personalized_pagerank([d])
        self.assertLess(personal[a], personal[e])
        hubs, authorities = self.g.hits()
        self.assertEqual(len(hubs), len(authorities))
        for scores in (self.g.closeness_centrality(), self.g.harmonic_centrality(), self.g.article_rank(),
                       self.g.eigenvector_centrality(), self.g.spread_activation([a])):
            self.assertEqual(scores.keys(), set(self.n))

    def test_communities(self) -> None:
        for labels in (self.g.louvain(), self.g.leiden(), self.g.strongly_connected_components()):
            self.assertEqual(len({labels[n] for n in self.n[:3]}), 1)
            self.assertNotEqual(labels[self.n[0]], labels[self.n[5]])
        self.assertEqual(self.g.label_propagation().keys(), set(self.n))
        per_node, total = self.g.triangle_count()
        self.assertEqual((set(per_node.values()), total), ({1}, 2))
        self.assertEqual(set(self.g.kcore().values()), {2})
        colors = self.g.coloring()
        self.assertNotEqual(colors[self.n[2]], colors[self.n[3]])
        chosen = self.g.maximal_independent_set()
        self.assertEqual(len(chosen), 2)

    def test_paths(self) -> None:
        a, b, c, d, e, f = self.n
        self.assertEqual(self.g.single_source_shortest_path(a)[e], 4.0)
        self.assertEqual(self.g.single_source_shortest_path(d)[a], float("inf"))
        path = self.g.astar(a, e)
        self.assertEqual((path.node_ids, path.total_weight), ([a, b, c, d, e], 4.0))
        self.assertEqual(self.g.astar(a, e, lambda node, goal: 0.0), path)
        self.assertIsNone(self.g.astar(e, a))
        with self.assertRaisesRegex(ZeroDivisionError, "division"):
            self.g.astar(a, e, lambda node, goal: 1 / 0)
        self.assertEqual(self.g.khop_reachable([a], 1), {a, b})
        self.assertIn(set(self.g.find_cycle()), ({a, b, c}, {d, e, f}))
        forest, weight = self.g.minimum_spanning_forest()
        self.assertEqual((len(forest), weight), (5, 5.0))
        self.assertEqual(self.g.max_flow(a, d), 1.0)

    def test_similarity_and_embeddings(self) -> None:
        a, b, c, *_ = self.n
        self.assertEqual(self.g.similarity(a, b, NodeSimilarity.COMMON_NEIGHBORS), 1.0)
        best = self.g.most_similar(a, 2)
        self.assertLessEqual(len(best), 2)
        self.assertNotIn(a, best)
        vectors = self.g.fastrp(16)
        self.assertEqual({len(v) for v in vectors.values()}, {16})
        self.assertEqual(self.g.fastrp(16), vectors)
        with self.assertRaises(ValueError):
            self.g.fastrp(16, 3, weights=[1.0])
        walks = self.g.node2vec_walks(2, 5)
        self.assertEqual(len(walks), 12)
        self.assertTrue(all(set(w) <= set(self.n) for w in walks))

    def test_getters_return_copies(self) -> None:
        a, b, *_ = self.n
        edge = self.edges[0]
        self.g.set_node_prop(a, "name", "Ada")
        self.g.set_edge_prop(edge, "since", "2020")
        self.assertEqual((self.g.get_node_label(a), self.g.get_node_prop(a, "name"), self.g.get_edge_prop(edge, "since")),
                         ("N", "Ada", "2020"))
        found = self.g.get_edge(edge)
        self.assertEqual((found["source_id"], found["target_id"], found["label"], found["weight"]), (a, b, "E", 1.0))
        self.assertIsNone(self.g.get_node_prop(a, "missing"))
        self.assertIsNone(self.g.get_node_label(10**6))
        self.assertIsNone(self.g.get_edge(10**6))

        def write() -> None:
            for i in range(3000):
                self.g.set_node_prop(a, "name", "Ada" * (1 + i % 50))

        writer = threading.Thread(target=write)
        writer.start()
        while writer.is_alive():
            self.assertEqual(set(self.g.get_node_prop(a, "name").split("Ada")), {""})
        writer.join()

    def test_empty_graph(self) -> None:
        g = GraphDB()
        self.assertEqual((g.pagerank_all(), g.louvain(), g.fastrp(8), g.node2vec_walks()), ({}, {}, {}, []))
        self.assertEqual((g.triangle_count(), g.hits(), g.minimum_spanning_forest()), (({}, 0), ({}, {}), ([], 0.0)))
        self.assertIsNone(g.find_cycle())


class ColdIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.store = ObjectStore.local(os.path.join(self.dir, "objects"))
        self.addCleanup(self.store.close)

    def fill(self, index: ColdIndex, n: int = 300) -> None:
        index.build(
            ([i, i + 1], [[float(i), 1.0], [float(i + 1), 1.0]],
             [{"year": 2000 + i % 10, "tags": ["even"]}, {"year": 2000 + (i + 1) % 10, "tags": ["odd"], "x": None}],
             ["red apple", None]) for i in range(0, n, 2))

    def test_build_open_search(self) -> None:
        with ColdIndex.create(self.store, "docs", 2, DistanceType.EUCLIDEAN) as index:
            self.fill(index)
            self.assertEqual(index.info().segment_rows, 300)
        with ColdIndex.open(self.store, "docs", cache_dir=os.path.join(self.dir, "cache"),
                            filter_copies=0, max_segments=4, lease_seconds=60) as index:
            self.assertEqual((index.dimension, index.info().metric), (2, DistanceType.EUCLIDEAN))
            hits = index.search([42.0, 1.0], k=3)
            self.assertEqual(hits[0].id, 42)
            self.assertEqual(hits[0].distance, 0.0)
            self.assertGreater(hits.stats.gets, 0)
            self.assertLessEqual(hits.stats.round_trips, hits.stats.round_trip_limit)
            self.assertGreater(index.info().memory_peak, 0)
            hits = index.search([42.0, 1.0], k=5, filter="year == 2003")
            self.assertEqual([h.id % 10 for h in hits], [3] * 5)
            self.assertEqual(hits.stats.rows_matched, 30)
            self.assertEqual(index.search([44.0, 1.0], k=1, filter={"tags": "odd", "year": {"$gte": 2005}})[0].id, 45)
            text = index.search(text="apple", k=4)
            self.assertTrue(all(h.id % 2 == 0 and h.distance is None and h.text_score > 0 for h in text))
            both = index.search([42.0, 1.0], text="red", k=1)
            self.assertEqual(both[0].id, 42)
            self.assertIsNotNone(both[0].distance)

    def test_writes_are_visible_at_once_and_durable(self) -> None:
        with ColdIndex.create(self.store, "w", 2, DistanceType.EUCLIDEAN) as index:
            index.add([7, 8], [[1.0, 0.0], [9.0, 0.0]], [{"k": "a"}, {"k": "b"}], ["one", "two"])
            other = ColdIndex.open(self.store, "w")
            self.addCleanup(other.close)
            index.add([7], [[5.0, 0.0]])
            index.delete([8, 12345])
            self.assertEqual([h.id for h in index.search([0.0, 0.0])], [7])
            self.assertEqual(index.search([5.0, 0.0])[0].distance, 0.0)
            self.assertEqual(list(index.search([0.0, 0.0], filter='k == "a"')), [])
            self.assertEqual(len(other.search([0.0, 0.0])), 2)
            other.refresh()
            self.assertEqual(len(other.search([0.0, 0.0])), 1)
            index.compact(full=True)
            info = index.info()
            self.assertEqual((info.pending_rows, info.segment_rows), (0, 1))
            index.warm()
            self.assertGreaterEqual(index.gc(3600), 0)

    def test_errors_say_why(self) -> None:
        with self.assertRaisesRegex(ColdIndexNotFound, "no index"):
            ColdIndex.open(self.store, "missing")
        index = ColdIndex.create(self.store, "e", 2)
        with self.assertRaises(ColdIndexConflict):
            ColdIndex.create(self.store, "e", 2)
        for bad in (lambda: index.search(), lambda: index.search([1.0]), lambda: index.search([1.0, 2.0], k=0),
                    lambda: index.search([1.0, 2.0], filter="year >"), lambda: index.add([1], [[1.0]]),
                    lambda: index.add([1, 2], [[1.0, 1.0]]), lambda: index.add([1], [[1.0, 1.0]], [{}, {}])):
            with self.assertRaises(ValueError):
                bad()
        with self.assertRaises(TypeError):
            index.add([1], [[1.0, 1.0]], [{"a": {"b": 1}}])

        def broken():
            yield [1], [[1.0, 1.0]]
            raise KeyError("source failed")

        with self.assertRaisesRegex(KeyError, "source failed"):
            index.build(broken())
        self.assertEqual(index.info().segment_rows, 0)
        self.store.close()
        self.assertEqual(list(index.search([1.0, 1.0])), [])
        index.close()
        index.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            index.search([1.0, 1.0])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            ColdIndex.open(self.store, "e")

    def test_searches_from_threads_survive_close(self) -> None:
        index = ColdIndex.create(self.store, "t", 2, DistanceType.EUCLIDEAN)
        self.fill(index)
        problems: list[BaseException] = []

        def work() -> None:
            try:
                while True:
                    assert index.search([5.0, 1.0], k=1)[0].id == 5
            except RuntimeError as e:
                if "closed" not in str(e):
                    problems.append(e)
            except BaseException as e:
                problems.append(e)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        index.search([5.0, 1.0], k=1)
        index.close()
        for t in threads:
            t.join(20)
        self.assertEqual(problems, [])


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = Database.open(None, 2, IndexType.FLAT)
        self.addCleanup(self.db.close)
        for i, (color, votes) in enumerate((("red", 1), ("blue", 90), ("red", 50), ("red", 2))):
            self.db.add_vector([float(i), 0.0], metadata={"color": color, "votes": votes})

    def test_phases(self) -> None:
        with Pipeline(self.db).add_ann(4).add_filter({"color": "red"}).add_expression("0.1 * _score + votes", 2) as pipe:
            self.assertEqual([r.index for r in pipe.execute([0.0, 0.0])], [2, 3])
            stats = pipe.get_stats()
            self.assertEqual((stats.input_counts, stats.output_counts), ([0, 4, 3], [4, 3, 2]))
            pipe.clear_phases()
            pipe.add_ann(4).add_callback(lambda index, score: -index).add_mmr(2, relevance=1.0)
            self.assertEqual([r.index for r in pipe.execute([3.0, 0.0])], [0, 1])

    def test_errors(self) -> None:
        pipe = Pipeline(self.db)
        with self.assertRaisesRegex(ValueError, "add_ann"):
            pipe.add_mmr()
        with self.assertRaisesRegex(ValueError, "no phases"):
            pipe.execute([0.0, 0.0])
        pipe.add_ann(4)
        with self.assertRaisesRegex(ValueError, "invalid expression"):
            pipe.add_expression("_score +")
        with self.assertRaisesRegex(ValueError, "invalid filter"):
            pipe.add_filter("color >")
        with self.assertRaises(ValueError):
            pipe.execute([0.0])
        pipe.add_callback(lambda index, score: 1 / 0)
        with self.assertRaises(ZeroDivisionError):
            pipe.execute([0.0, 0.0])
        self.db.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pipe.execute([0.0, 0.0])
        pipe.close()


class NamedVectorTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        store = NamedVectorStore()
        store.add_field("title", 2)
        store.add_field("image", 3, DistanceType.COSINE)
        store.insert(0, {"title": [0.0, 0.0], "image": [1.0, 0.0, 0.0]})
        store.insert(5, {"title": [3.0, 4.0]})
        self.assertEqual([(h.point_id, h.distance) for h in store.search("title", [0.0, 0.0], 9)], [(0, 0.0), (5, 5.0)])
        self.assertEqual([h.point_id for h in store.search("image", [1.0, 0.0, 0.0])], [0])
        store.update(5, {"title": [1.0, 0.0]})
        self.assertEqual(store.get(5, "title"), [1.0, 0.0])
        self.assertIsNone(store.get(5, "image"))
        with tempfile.TemporaryDirectory() as tmp:
            store.save(os.path.join(tmp, "nv"))
            with NamedVectorStore.load(os.path.join(tmp, "nv")) as again:
                self.assertEqual((again.count(), again.get(5, "title")), (2, [1.0, 0.0]))
        self.assertTrue(store.delete(0))
        self.assertFalse(store.delete(0))
        self.assertEqual(store.count(), 1)
        store.remove_field("image")
        self.assertEqual(store.field_count(), 1)
        for error, bad in ((KeyError, lambda: store.search("image", [1.0])), (ValueError, lambda: store.insert(1, {})),
                           (ValueError, lambda: store.insert(1, {"title": [1.0]})),
                           (RuntimeError, lambda: store.insert(5, {"title": [1.0, 1.0]})),
                           (RuntimeError, lambda: store.update(9, {"title": [1.0, 1.0]}))):
            with self.assertRaises(error):
                bad()
        store.close()


class ConsistencyTests(unittest.TestCase):
    def test_levels(self) -> None:
        mgr = ConsistencyManager(ConsistencyLevel.EVENTUAL)
        self.addCleanup(mgr.close)
        self.assertTrue(mgr.allows(lag_ms=10**6))
        self.assertFalse(mgr.allows(level=ConsistencyLevel.STRONG))
        bounded = {"level": ConsistencyLevel.BOUNDED_STALENESS, "max_staleness_ms": 100}
        self.assertTrue(mgr.allows(lag_ms=100, **bounded))
        self.assertFalse(mgr.allows(lag_ms=101, **bounded))
        session = mgr.new_session()
        mgr.record_write(session, 40)
        self.assertEqual(mgr.session_position(session), 40)
        self.assertTrue(mgr.allows(level=ConsistencyLevel.SESSION, session=session, position=40))
        self.assertFalse(mgr.allows(level=ConsistencyLevel.SESSION, session=session, position=39))
        self.assertFalse(mgr.allows(level=ConsistencyLevel.SESSION, session=session + 99, position=99))
        with self.assertRaises(KeyError):
            mgr.record_write(session + 99, 1)


if __name__ == "__main__":
    unittest.main()
