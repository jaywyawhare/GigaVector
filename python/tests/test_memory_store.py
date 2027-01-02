"""MemoryStore ranks contexts exactly as a scan in full precision does."""
import math
import random
import threading
import unittest

import gigavector as gv

DIM = 16


def _store():
    db = gv.Database.open(None, DIM, gv.IndexType.FLAT)
    return gv.MemoryStore(db, config=gv.MemoryStoreConfig(content_dimension=DIM, context_dimension=DIM))


def _scan(store, q, limit):
    q_norm = math.sqrt(sum(x * x for x in q)) or 1.0
    scored = [(mid, 1.0 - sum(a * b for a, b in zip(q, row)) / (q_norm * norm)) for mid, row, norm in store._contexts]
    scored.sort(key=lambda x: x[1])
    return scored[:limit]


def _rows(kind, n, rng):
    def gauss():
        return [rng.gauss(0, 1) for _ in range(DIM)]
    base = gauss()
    make = {
        "random": gauss,
        "duplicates": lambda: list(base) if rng.random() < 0.5 else gauss(),
        "near_ties": lambda: [x * (1 + rng.random() * 1e-9) for x in base],
        "scales": lambda: [x * 10.0 ** rng.randint(-200, 120) for x in gauss()],
        "zeros": lambda: [0.0] * DIM if rng.random() < 0.2 else gauss(),
        "lengths": lambda: gauss()[:rng.choice((DIM, DIM - 1))],
        "infinite": lambda: [math.inf] + gauss()[1:] if rng.random() < 0.01 else gauss(),
    }[kind]
    return [make() for _ in range(n)]


class TestContextRanking(unittest.TestCase):
    def test_contexts_rank_as_a_full_scan(self):
        for kind in ("random", "duplicates", "near_ties", "scales", "zeros", "lengths", "infinite"):
            with self.subTest(kind=kind):
                rng = random.Random(kind)
                store = _store()
                for _ in range(2):
                    for row in _rows(kind, 700, rng):
                        store.insert([rng.random() for _ in range(DIM)], row)
                    queries = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(6)]
                    for q in queries + [list(store._contexts[3][1]), [0.0] * DIM]:
                        self.assertEqual(repr(store._nearest_contexts(q, 30)), repr(_scan(store, q, 30)))

    def test_random_contexts_use_the_index(self):
        rng = random.Random(5)
        store = _store()
        for row in _rows("random", 600, rng):
            store.insert(row, row)
        store.search([1.0] * DIM, k=5)
        self.assertIsNotNone(store._context_index)
        self.assertEqual(store._context_index.count, 600)

    def test_search_while_inserting(self):
        rng = random.Random(6)
        store = _store()
        rows = _rows("random", 3000, rng)
        for row in rows[:600]:
            store.insert(row, row)
        failures = []

        def search():
            try:
                for _ in range(60):
                    hits = store._nearest_contexts(rows[7], 30)
                    if hits[0][0] != 7 or len(hits) != 30:
                        raise AssertionError(hits)
            except Exception as e:
                failures.append(e)

        threads = [threading.Thread(target=search) for _ in range(4)]
        for t in threads:
            t.start()
        for row in rows[600:]:
            store.insert(row, row)
        for t in threads:
            t.join()
        self.assertEqual(failures, [])
        self.assertEqual(store._nearest_contexts(rows[9], 30), _scan(store, rows[9], 30))


if __name__ == "__main__":
    unittest.main()
