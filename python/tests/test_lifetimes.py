"""Memory that C still uses must outlive the Python call or object that made it.

Snippets that can crash the interpreter run in a child process whose freed memory is overwritten.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

import gigavector as gv
from gigavector import _core

_PRELUDE = """
import gc, socket, sys, time
import gigavector as gv

def database(rows=4):
    db = gv.Database.open(None, dimension=3, index=gv.IndexType.FLAT)
    for i in range(rows):
        db.add_vector([1.0, float(i), 0.0], {"color_name_of_row": "red" if i % 2 else "blue"})
    return db

def refused(call, *args):
    try:
        call(*args)
    except (RuntimeError, ValueError):
        return
    raise SystemExit(f"{call} worked on closed memory")

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
"""


def setUpModule() -> None:
    if sys.platform == "win32":
        raise unittest.SkipTest("subsystem CFFI bindings need Windows-native validation (cross-DLL heap)")


class LifetimeCase(unittest.TestCase):
    def survive(self, snippet: str) -> None:
        """Run ``snippet`` in a child process; it must exit cleanly."""
        env = dict(os.environ, GV_ALLOC="libc", PYTHONMALLOC="malloc", MALLOC_PERTURB_="85", MallocScribble="1",
                   PYTHONFAULTHANDLER="1")
        done = subprocess.run([sys.executable, "-c", _PRELUDE + textwrap.dedent(snippet)], env=env,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


class TestMigration(LifetimeCase):
    def test_source_outlives_init(self) -> None:
        mig = gv.Migration([[1.0, 2.0]] * 8, 2, gv.IndexType.FLAT)
        self.assertEqual(list(mig._source), [1.0, 2.0] * 8)
        mig.close()


class TestStructStrings(LifetimeCase):
    def test_group_by(self) -> None:
        self.survive("""
            db = database()
            groups = gv.GroupedSearch.search(db._db, [1.0, 0.0, 0.0], gv.GroupSearchConfig("color_name_of_row"))
            assert sorted(g.group_value for g in groups) == ["blue", "red"], groups
        """)

    def test_context_graph(self) -> None:
        self.survive("""
            graph = gv.ContextGraph(gv.ContextGraphConfig(embedding_dimension=3, similarity_threshold=0.0))
            graph.add_entities([gv.GraphEntity(name=n, user_id="user1", embedding=[1.0, 0.0, 0.0])
                                for n in ("alice", "bobby")])
            graph.add_relationships([gv.GraphRelationship("rel_1", "alice", "bobby", "likes")])
            found = graph.get_related("alice")
            assert [(r.source_name, r.relationship_type, r.destination_name) for r in found] \\
                == [("alice", "likes", "bobby")], found
        """)

    def test_memory_metadata(self) -> None:
        self.survive("""
            layer = gv.MemoryLayer(database(0))
            meta = gv.MemoryMetadata(source="chat_42", extraction_metadata="extract",
                                     related_memory_ids=("rel_one", "rel_two"))
            memory = layer.add("text", [1.0, 0.0, 0.0], meta)
            for _ in range(2):
                got = layer.get(memory).metadata
                assert (got.source, got.extraction_metadata, got.related_memory_ids) \\
                    == ("chat_42", "extract", ("rel_one", "rel_two")), got
                assert layer.update(memory, metadata=meta)
        """)

    def test_webhook(self) -> None:
        seen = []

        class Lib:
            def __getattr__(self, name):
                return getattr(real, name)

            def gv_webhook_register(self, mgr, webhook_id, config):
                seen.append((_core._str(config.url), _core._str(config.secret)))
                return 0

        real = _core.lib
        manager = gv.WebhookManager()
        with mock.patch.object(_core, "lib", Lib()):
            manager.register("hook", gv.WebhookConfig(url="http://host/one", secret="0123456789abcde"))
        self.assertEqual(seen, [("http://host/one", "0123456789abcde")])


class TestTransactions(LifetimeCase):
    def test_mvcc_manager_outlives_transaction(self) -> None:
        self.survive("""
            txn = gv.MVCCManager(3).begin()
            gc.collect()
            slot = txn.add_vector([1.0, 2.0, 3.0])
            assert txn.get_vector(slot, 3) == [1.0, 2.0, 3.0]
            txn.commit()
        """)

    def test_mvcc_manager_closed(self) -> None:
        self.survive("""
            mgr = gv.MVCCManager(3)
            txn = mgr.begin()
            mgr.close()
            refused(txn.add_vector, [1.0, 2.0, 3.0])
            refused(txn.commit)
            assert txn.count == 0 and txn.status == gv.TxnStatus.ABORTED
        """)

    def test_mvcc_after_commit(self) -> None:
        self.survive("""
            mgr = gv.MVCCManager(3)
            for end, status in ("commit", gv.TxnStatus.COMMITTED), ("rollback", gv.TxnStatus.ABORTED):
                with mgr.begin() as txn:
                    number = txn.id
                    getattr(txn, end)()
                junk = [bytes(120) for _ in range(1000)]
                assert txn.status == status and txn.id == number
                refused(txn.add_vector, [1.0, 2.0, 3.0])
                refused(txn.commit)
                assert txn.count == 0
        """)

    def test_database_closed(self) -> None:
        self.survive("""
            db = database()
            txn, other = db.begin(), db.begin()
            txn.add_vector([1.0, 2.0, 3.0])
            db.close()
            refused(txn.search, [1.0, 0.0, 0.0], 1)
            refused(txn.commit)
            other.rollback()
        """)

    def test_database_after_commit(self) -> None:
        self.survive("""
            db = database()
            for end in "commit", "rollback":
                txn = db.begin()
                getattr(txn, end)()
                refused(txn.add_vector, [1.0, 2.0, 3.0])
                refused(txn.search, [1.0, 0.0, 0.0], 1)
                refused(txn.delete, 0)
        """)


class TestClosedDatabase(LifetimeCase):
    """Closing a database closes what was built on it."""

    def test_engines(self) -> None:
        cases = {
            "sql": """
                x = gv.SQLEngine(db)
                db.close()
                refused(x.execute, "SELECT * FROM vectors LIMIT 1")
                refused(x.explain, "SELECT * FROM vectors LIMIT 1")
            """,
            "conditions": """
                x = gv.CondManager(db)
                db.close()
                refused(x.update_metadata, 0, "a", "b", [])
                refused(x.update_vector, 0, [1.0, 0.0, 0.0], [])
                refused(x.delete, 0, [])
                refused(x.get_version, 0)
            """,
            "hybrid": """
                x = gv.HybridSearcher(db, gv.BM25Index())
                db.close()
                refused(x.search, [1.0, 0.0, 0.0], None, 1)
            """,
            "memory": """
                x = gv.MemoryLayer(db)
                db.close()
                refused(x.add, "text", [1.0, 0.0, 0.0])
            """,
            "vacuum": """
                x = gv.VacuumManager(db, gv.VacuumConfig(interval_sec=1))
                x.start_auto()
                db.close()
                refused(x.get_fragmentation)
                refused(x.run)
            """,
            "expiry": """
                x = gv.TTLManager(gv.TTLConfig(cleanup_interval_seconds=1))
                x.start_background_cleanup(db)
                db.close()
                time.sleep(1.5)
                assert not x.is_background_cleanup_running()
            """,
            "bound expiry": """
                x = gv.TTLManager()
                x.bind_database(db)
                db.close()
                refused(x.set, 0, 60)
            """,
            "shards": """
                x = gv.ShardManager()
                x.add_shard(0, "local")
                x.attach_local(0, db)
                db.close()
                refused(x.rebalance_start)
            """,
        }
        for name, snippet in cases.items():
            with self.subTest(name):
                self.survive("db = database()\n" + textwrap.dedent(snippet) + "x.close()\n")

    def test_vacuum_holds_database(self) -> None:
        self.survive("""
            vacuum = gv.VacuumManager(database())
            gc.collect()
            assert vacuum.get_fragmentation() == 0.0
        """)

    def test_agents(self) -> None:
        if "curl" not in gv.build_features():
            self.skipTest("needs libcurl")
        self.survive("""
            db = database()
            agent = gv.Agent(db, gv.AgentConfig(api_key="sk-" + "a" * 48))
            engine = gv.InferenceEngine(db, gv.InferenceConfig(api_key="sk-" + "a" * 48, dimension=3))
            db.close()
            refused(agent.set_schema_hint, "{}")
            refused(engine.add, "text")
        """)

    def test_rebound_expiry_stays_open(self) -> None:
        self.survive("""
            first, second = database(), database()
            ttl = gv.TTLManager()
            ttl.bind_database(first)
            ttl.bind_database(second)
            first.close()
            ttl.set(0, 60)
            second.close()
            refused(ttl.set, 0, 60)
        """)

    def test_expiry_dropped_without_close(self) -> None:
        self.survive("""
            ttl = gv.TTLManager(gv.TTLConfig(cleanup_interval_seconds=1))
            ttl.start_background_cleanup(database())
            del ttl
            gc.collect()
            time.sleep(1.5)
        """)


class TestServers(LifetimeCase):
    _START = """
        port = free_port()
        db = database()
        server = gv.Server(db, gv.ServerConfig(port=port, bind_address="127.0.0.1", api_key="k" * 32,
                                               enable_logging=False))
        server.start()
        socket.create_connection(("127.0.0.1", port), 5).close()
    """
    _STOPPED = """
        try:
            socket.create_connection(("127.0.0.1", port), 5).close()
        except ConnectionRefusedError:
            pass
        else:
            raise SystemExit("the server still runs")
    """

    @unittest.skipUnless("microhttpd" in gv.build_features(), "needs libmicrohttpd")
    def test_database_closed(self) -> None:
        self.survive(textwrap.dedent(self._START) + "db.close()\n" + textwrap.dedent(self._STOPPED)
                     + "refused(server.get_stats)\nserver.close()\n")

    @unittest.skipUnless("microhttpd" in gv.build_features(), "needs libmicrohttpd")
    def test_dropped_without_close(self) -> None:
        self.survive(textwrap.dedent(self._START) + "del server\ngc.collect()\n" + textwrap.dedent(self._STOPPED))

    def test_managers_closed(self) -> None:
        for name, kind in (("auth_manager", "AuthManager"), ("rbac", "RBACManager"), ("quota", "QuotaManager")):
            with self.subTest(name):
                self.survive(f"""
                    manager = gv.{kind}()
                    server = gv.Server(database(), gv.ServerConfig({name}=manager))
                    manager.close()
                    refused(server.get_stats)
                """)

    def test_graph_closed(self) -> None:
        self.survive("""
            server = gv.Server(database())
            first, second = gv.KnowledgeGraph(), gv.KnowledgeGraph()
            server.set_graphs(kg=first)
            server.set_graphs(kg=second)
            first.close()
            server.get_stats()
            second.close()
            refused(server.get_stats)
        """)


class TestGrpcServer(LifetimeCase):
    def test_database_closed(self) -> None:
        self.survive("""
            port = free_port()
            db = database()
            server = gv.GrpcServer(db, gv.GrpcConfig(port=port, bind_address="127.0.0.1", allow_unauthenticated=True))
            server.start()
            db.close()
            refused(server.start)
            server.close()
        """)


class TestReplication(LifetimeCase):
    _START = """
        leader, follower = database(), database()
        mgr = gv.ReplicationManager(leader, gv.ReplicationConfig(node_id="a", listen_address="127.0.0.1:0"))
        mgr.add_follower("b", "127.0.0.1:1")
        mgr.register_follower_db("b", follower)
        layer = gv.MemoryLayer(follower)
        mgr.register_follower_memory("b", layer)
    """

    def test_databases_closed(self) -> None:
        for name in "leader", "follower":
            with self.subTest(name):
                self.survive(textwrap.dedent(self._START) + f"{name}.close()\n"
                             "refused(mgr.route_read_db)\nrefused(mgr.get_stats)\nmgr.close()\n")

    def test_removed_follower(self) -> None:
        self.survive(textwrap.dedent(self._START) + "mgr.remove_follower('b')\nfollower.close()\nmgr.get_stats()\n")

    def test_routed_reads(self) -> None:
        self.survive(textwrap.dedent(self._START) + textwrap.dedent("""
            mgr.sync_commit(1000)
            mgr.set_read_policy(gv.ReadPolicy.ROUND_ROBIN)
            db = mgr.route_read_db()
            memory = mgr.route_read_memory(gv.MemoryLayer(leader))
            assert db._db == follower._db and memory._layer == layer._layer
            del mgr, follower, layer
            gc.collect()
            assert db.count == 4
            memory.search([1.0, 0.0, 0.0], 1)
        """))

    def test_routed_reads_closed(self) -> None:
        self.survive(textwrap.dedent(self._START) + textwrap.dedent("""
            mgr.sync_commit(1000)
            mgr.set_read_policy(gv.ReadPolicy.ROUND_ROBIN)
            db = mgr.route_read_db()
            memory = mgr.route_read_memory(gv.MemoryLayer(leader))
            follower.close()
            refused(db.search, [1.0, 0.0, 0.0], 1)
            refused(memory.search, [1.0, 0.0, 0.0], 1)
        """))

    def test_routed_reads_release_the_follower(self) -> None:
        self.survive("import faulthandler, threading\nfaulthandler.dump_traceback_later(30, exit=True)\n"
                     + textwrap.dedent(self._START) + textwrap.dedent("""
            mgr.sync_commit(1000)
            mgr.set_read_policy(gv.ReadPolicy.ROUND_ROBIN)
            closed, dropped, raw, held = mgr.route_read_db(), mgr.route_read_db(), mgr.route_read(), mgr.route_read_db()
            assert closed._db == dropped._db == raw == held._db == follower._db
            closed.close()
            del dropped, raw
            gc.collect()
            removal = threading.Thread(target=mgr.remove_follower, args=("b",))
            removal.start()
            removal.join(0.3)
            assert removal.is_alive() and held.count == 4
            held.close()
            removal.join()
            assert mgr.list_replicas() == []
        """))

    def test_routed_while_registering(self) -> None:
        self.survive("from unittest import mock\nfrom gigavector import _core\n" + textwrap.dedent(self._START)
                     + textwrap.dedent("""
            mgr.sync_commit(1000)
            mgr.set_read_policy(gv.ReadPolicy.ROUND_ROBIN)
            real, seen = _core.lib, []

            class Lib:
                def __getattr__(self, name):
                    return getattr(real, name)

                def gv_replication_register_follower_db(self, *args):
                    status = real.gv_replication_register_follower_db(*args)
                    seen.append(mgr.route_read_db()._db)
                    return status

                def gv_replication_register_follower_memory(self, *args):
                    status = real.gv_replication_register_follower_memory(*args)
                    seen.append(mgr.route_read_memory(None)._layer)
                    return status

            other = database()
            other_layer = gv.MemoryLayer(other)
            with mock.patch.object(_core, "lib", Lib()):
                mgr.register_follower_db("b", other)
                mgr.register_follower_memory("b", other_layer)
            assert seen == [other._db, other_layer._layer], seen
            follower.close()
            mgr.get_stats()
        """))

    def test_routed_read_outlives_manager(self) -> None:
        self.survive(textwrap.dedent(self._START) + textwrap.dedent("""
            mgr.sync_commit(1000)
            mgr.set_read_policy(gv.ReadPolicy.ROUND_ROBIN)
            db, raw = mgr.route_read_db(), mgr.route_read()
            mgr.close()
            db.close()
            del raw
            gc.collect()
        """))


class TestBorrowedHandles(LifetimeCase):
    def test_namespace_database(self) -> None:
        self.survive("""
            mgr = gv.NamespaceManager()
            mgr.create(gv.NamespaceConfig(name="a", dimension=3, index_type=gv.NSIndexType.FLAT)).close()
            db = mgr.get("a").database()
            gc.collect()
            mgr.delete("a")
            db.add_vector([1.0, 0.0, 0.0])
            assert db.count == 1
            mgr.close()
            refused(db.add_vector, [1.0, 0.0, 0.0])
        """)

    def test_cluster_shard_manager(self) -> None:
        self.survive("""
            shards = gv.Cluster(gv.ClusterConfig(node_id="a", listen_address="127.0.0.1:0")).get_shard_manager()
            gc.collect()
            shards.add_shard(0, "here")
            assert [s.shard_id for s in shards.list_shards()] == [0]
        """)

    def test_cluster_shard_database(self) -> None:
        self.survive("""
            cluster = gv.Cluster(gv.ClusterConfig(node_id="a", listen_address="127.0.0.1:0"))
            cluster.get_shard_manager().add_shard(0, "here")
            db = database()
            cluster.get_shard_manager().attach_local(0, db)
            del db
            gc.collect()
            junk = [bytes(4096) for _ in range(1000)]
            db = gv.Database.borrow(cluster.get_shard_manager().get_local_db_handle(0), 3)
            assert db.count == 4
            second = database()
            cluster.get_shard_manager().attach_local(0, second)
            second.close()
            refused(cluster.get_stats)
        """)

    def test_cluster_closed(self) -> None:
        self.survive("""
            cluster = gv.Cluster(gv.ClusterConfig(node_id="a", listen_address="127.0.0.1:0"))
            shards = cluster.get_shard_manager()
            cluster.close()
            refused(shards.list_shards)
        """)


class TestClosedParts(LifetimeCase):
    """Closing an index, context or client closes what still uses it."""

    def test_bm25(self) -> None:
        self.survive("""
            bm25 = gv.BM25Index()
            bm25.add_document(0, "some words")
            hybrid = gv.HybridSearcher(database(), bm25)
            bm25.close()
            refused(hybrid.search_text_only, "words", 1)
        """)

    def test_gpu_context(self) -> None:
        self.survive("""
            with gv.GPUContext() as ctx:
                index = gv.GPUIndex(ctx, [[1.0, 2.0]])
            refused(index.search, [1.0, 2.0], gv.GPUSearchParams(k=1))
            index.close()
        """)

    def test_llm_and_embeddings(self) -> None:
        if "curl" not in gv.build_features():
            self.skipTest("needs libcurl")
        self.survive("""
            llm = gv.LLM(gv.LLMConfig(gv.LLMProvider.CUSTOM, "k" * 40, "m", base_url="http://127.0.0.1:9/v1"))
            graph = gv.ContextGraph(gv.ContextGraphConfig(llm=llm))
            llm.close()
            refused(graph.extract, "Ann knows Bob.")

            def service():
                return gv.EmbeddingService(gv.EmbeddingConfig(gv.EmbeddingProvider.CUSTOM, "k" * 40, "m",
                                                              "http://127.0.0.1:9/v1", 3))
            made = service()
            graph = gv.ContextGraph(gv.ContextGraphConfig(embedding_service=made, embedding_dimension=3))
            made.close()
            refused(graph.add_entities, [gv.GraphEntity(name="Ann")])

            made = service()
            layer = gv.MemoryLayer(database(), gv.MemoryLayerConfig(
                enable_context_graph=True,
                context_graph_config=gv.ContextGraphConfig(embedding_service=made, embedding_dimension=3)))
            made.close()
            refused(layer.add, "Ann knows Bob.", [1.0, 0.0, 0.0])
        """)


class TestFailedConstruction(LifetimeCase):
    """An object that could not be made does not keep its database from closing."""

    def test_failed_create(self) -> None:
        self.survive("""
            from unittest import mock
            from gigavector import _core
            real = _core.lib

            class Refusing:
                def __getattr__(self, name):
                    refuse = name.startswith("gv_") and name.endswith("_create") and "config" not in name
                    return (lambda *args: _core.ffi.NULL) if refuse else getattr(real, name)

            for make in (gv.Server, gv.GrpcServer, gv.HybridSearcher, gv.MemoryLayer, gv.CondManager, gv.SQLEngine,
                         gv.Pipeline, gv.VacuumManager, gv.InferenceEngine,
                         lambda db: gv.Agent(db, gv.AgentConfig(api_key="k")),
                         lambda db: gv.ReplicationManager(db, gv.ReplicationConfig("a", "127.0.0.1:0"))):
                db = database()
                with mock.patch.object(_core, "lib", Refusing()):
                    try:
                        make(db)
                    except RuntimeError as e:
                        kept = e
                    else:
                        raise SystemExit(f"{make} did not fail")
                db.close()
                assert db._db == _core.ffi.NULL
        """)

    def test_bad_server_config(self) -> None:
        self.survive("""
            db = database()
            try:
                gv.Server(db, gv.ServerConfig(tls_cert_pem="x"))
            except ValueError as e:
                kept = e
            db.close()
            refused(db.search, [1.0, 0.0, 0.0], 1)
        """)


@unittest.skipUnless(hasattr(os, "fork"), "needs fork")
class TestFork(LifetimeCase):
    """Threads do not survive a fork, so the child must not wait for them when it drops an object."""

    _MAKE = {
        "server": """
            made = gv.Server(db, gv.ServerConfig(port=free_port(), bind_address="127.0.0.1", api_key="k" * 32,
                                                 enable_logging=False))
            if "microhttpd" in gv.build_features():
                made.start()
        """,
        "grpc": """
            made = gv.GrpcServer(db, gv.GrpcConfig(port=free_port(), bind_address="127.0.0.1",
                                                   allow_unauthenticated=True))
            made.start()
        """,
        "expiry": """
            made = gv.TTLManager(gv.TTLConfig(cleanup_interval_seconds=60))
            made.start_background_cleanup(db)
        """,
        "vacuum": """
            made = gv.VacuumManager(db, gv.VacuumConfig(interval_sec=60))
            made.start_auto()
        """,
        "replication": """
            made = gv.ReplicationManager(db, gv.ReplicationConfig(node_id="a", listen_address="127.0.0.1:0",
                                                                  allow_unauthenticated=True))
            made.start()
        """,
        "cluster": """
            made = gv.Cluster(gv.ClusterConfig(node_id="a", listen_address="127.0.0.1:0", allow_unauthenticated=True))
            made.start()
        """,
        "webhooks": "made = gv.WebhookManager()",
        "database file": """
            import tempfile
            made = gv.Database.open(tempfile.mkdtemp() + "/a.db", dimension=3)
            made.add_vector([1.0, 0.0, 0.0])
        """,
    }

    def test_child_exits(self) -> None:
        for name, make in self._MAKE.items():
            with self.subTest(name):
                self.survive("import os, signal\ndb = database()\n" + textwrap.dedent(make) + textwrap.dedent("""
                    for drop in True, False:
                        child = os.fork()
                        if child == 0:
                            if drop:
                                del made
                                gc.collect()
                            sys.exit(0)
                        for _ in range(100):
                            done, status = os.waitpid(child, os.WNOHANG)
                            if done:
                                break
                            time.sleep(0.1)
                        else:
                            os.kill(child, signal.SIGKILL)
                            os.waitpid(child, 0)
                            raise SystemExit(f"the forked child hangs, {drop=}")
                        assert status == 0, status
                    made.close()
                """))


class TestCloseOrder(LifetimeCase):
    def test_objects_made_during_close(self) -> None:
        self.survive("""
            import threading
            sys.setswitchinterval(1e-6)

            def make():
                kept = []
                try:
                    while True:
                        kept.append(gv.CondManager(db))
                except RuntimeError:
                    pass

            for _ in range(10):
                db = database()
                first = [gv.CondManager(db) for _ in range(3000)]
                threads = [threading.Thread(target=make) for _ in range(4)]
                for t in threads:
                    t.start()
                time.sleep(0.005)
                db.close()
                for t in threads:
                    t.join()
                assert not db._db
        """)

    def test_failing_part(self) -> None:
        self.survive("""
            db = database()
            bad, good = gv.CondManager(db), gv.SQLEngine(db)

            def close():
                raise KeyError("no")

            bad.close = close
            try:
                db.close()
            except KeyError:
                pass
            else:
                raise SystemExit("the failure was hidden")
            assert not db._db
            refused(good.execute, "SELECT * FROM vectors LIMIT 1")
            del bad.close
        """)

    def test_collected_in_one_cycle(self) -> None:
        for name, make in {
            "expiry": "x = gv.TTLManager(gv.TTLConfig(cleanup_interval_seconds=1)); x.start_background_cleanup(db)",
            "vacuum": "x = gv.VacuumManager(db, gv.VacuumConfig(interval_sec=1)); x.start_auto()",
            "transaction": "x = db.begin(); x.add_vector([1.0, 2.0, 3.0])",
            "hybrid": "bm25 = gv.BM25Index(); x = gv.HybridSearcher(db, bm25)",
        }.items():
            with self.subTest(name):
                self.survive(f"""
                    from unittest import mock
                    from gigavector import _core
                    real, freed = _core.lib, []

                    class Lib:
                        def __getattr__(self, name):
                            found = getattr(real, name)
                            if not name.endswith(("_destroy", "_close", "_rollback")):
                                return found
                            return lambda *args: (freed.append(name), found(*args))[1]

                    def cycle():
                        db = database()
                        {make}
                        db.cycle = [db, x]

                    gc.disable()
                    with mock.patch.object(_core, "lib", Lib()):
                        cycle()
                        gc.collect()
                    time.sleep(0.1)
                    assert freed.count("gv_db_close") == 1 and freed.index("gv_db_close") > 0, freed
                """)

    def test_calls_in_flight(self) -> None:
        cases = {
            "hybrid": ("gv.HybridSearcher(db, bm25)", "x.search([1.0, 0.0, 0.0], 'words', 50)"),
            "memory": ("gv.MemoryLayer(db)", "x.search([1.0, 0.0, 0.0], 50)"),
            "sql": ("gv.SQLEngine(db)", "x.execute('SELECT * FROM vectors LIMIT 500')"),
            "conditions": ("gv.CondManager(db)", "x.update_metadata(1, 'a', 'b', [])"),
            "transaction": ("db.begin()", "x.search([1.0, 0.0, 0.0], 50)"),
            "vacuum": ("gv.VacuumManager(db)", "x.get_fragmentation()"),
            "expiry": ("gv.TTLManager()", "x.cleanup_expired(db)"),
        }
        for closed in "db", "bm25", "x":
            for name, (make, call) in cases.items():
                if closed == "bm25" and name != "hybrid":
                    continue
                with self.subTest(name, closed=closed):
                    self.survive(f"""
                        import threading
                        bm25 = gv.BM25Index()
                        for i in range(2000):
                            bm25.add_document(i, "some words " * 5)

                        def work():
                            try:
                                while True:
                                    {call}
                            except (RuntimeError, ValueError):
                                pass

                        for _ in range(2):
                            db = database(3000)
                            x = {make}
                            threads = [threading.Thread(target=work, daemon=True) for _ in range(4)]
                            for t in threads:
                                t.start()
                            time.sleep(0.05)
                            {closed}.close()
                            if {name == "expiry"}:
                                x.close()
                            for t in threads:
                                t.join(20)
                                assert not t.is_alive()
                            if "{closed}" == "bm25":
                                break
                    """)


class TestOldCallers(LifetimeCase):
    def test_other_llm_objects_are_ignored(self) -> None:
        class Slotted:
            __slots__ = ()

        for other in object(), Slotted():
            gv.ContextGraph(gv.ContextGraphConfig(llm=other, embedding_service=other)).close()

    def test_vacuum_keyword(self) -> None:
        self.survive("""
            db = database()
            for vacuum in gv.VacuumManager(db_ptr=db), gv.VacuumManager(db_ptr=db._db), gv.VacuumManager(db=db):
                assert vacuum.get_fragmentation() == 0.0
            try:
                gv.VacuumManager()
            except TypeError:
                pass
            else:
                raise SystemExit("a vacuum without a database")
        """)


if __name__ == "__main__":
    unittest.main()
