"""Pure-Python HTTP server for the GigaVector dashboard.

Uses only ``http.server`` (stdlib) so no C dependencies are needed.
The server calls :class:`~gigavector.Database` methods directly.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import mimetypes
import os
import re
import secrets
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from gigavector._core import Database

_GET_ROUTES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^/health$"), "_handle_health"),
    (re.compile(r"^/stats$"), "_handle_stats"),
    (re.compile(r"^/api/dashboard/info$"), "_handle_dashboard_info"),
    (re.compile(r"^/api/detailed-stats$"), "_handle_detailed_stats"),
    (re.compile(r"^/vectors/scroll$"), "_handle_vectors_scroll"),
    (re.compile(r"^/vectors/(\d+)$"), "_handle_vector_get"),
    (re.compile(r"^/api/namespaces$"), "_handle_namespaces_list"),
    (re.compile(r"^/api/namespaces/([^/]+)/info$"), "_handle_namespace_info"),
    (re.compile(r"^/api/tenants$"), "_handle_tenants_list"),
    (re.compile(r"^/api/tenants/([^/]+)/info$"), "_handle_tenant_info"),
    (re.compile(r"^/api/quotas/([^/]+)$"), "_handle_quota_get"),
    (re.compile(r"^/api/graph/stats$"), "_handle_graph_stats"),
    (re.compile(r"^/api/graph/node/(\d+)$"), "_handle_graph_node_get"),
    (re.compile(r"^/api/graph/edges/(\d+)$"), "_handle_graph_edges_get"),
    (re.compile(r"^/api/graph/bfs$"), "_handle_graph_bfs"),
    (re.compile(r"^/api/graph/all$"), "_handle_graph_all"),
    (re.compile(r"^/api/graph/shortest-path$"), "_handle_graph_shortest_path"),
    (re.compile(r"^/api/graph/pagerank/(\d+)$"), "_handle_graph_pagerank"),
    (re.compile(r"^/api/backups/header$"), "_handle_backup_header"),
    (re.compile(r"^/api/collections$"), "_handle_collections_list"),
    (re.compile(r"^/api/collections/([^/]+)$"), "_handle_collection_get"),
    (re.compile(r"^/api/cluster/info$"), "_handle_cluster_info"),
    (re.compile(r"^/api/cluster/shards$"), "_handle_cluster_shards"),
    (re.compile(r"^/api/snapshots$"), "_handle_snapshots_list"),
    (re.compile(r"^/api/schema$"), "_handle_schema_get"),
    (re.compile(r"^/openapi\.json$"), "_handle_openapi_json"),
    (re.compile(r"^/docs$"), "_handle_swagger_ui"),
]

_POST_ROUTES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^/vectors$"), "_handle_vectors_post"),
    (re.compile(r"^/search$"), "_handle_search"),
    (re.compile(r"^/api/profiler/run$"), "_handle_profiler_run"),
    (re.compile(r"^/search/range$"), "_handle_search_range"),
    (re.compile(r"^/compact$"), "_handle_compact"),
    (re.compile(r"^/save$"), "_handle_save"),
    (re.compile(r"^/api/sql/execute$"), "_handle_sql_execute"),
    (re.compile(r"^/api/sql/explain$"), "_handle_sql_explain"),
    (re.compile(r"^/api/backups$"), "_handle_backup_create"),
    (re.compile(r"^/api/backups/restore$"), "_handle_backup_restore"),
    (re.compile(r"^/api/import$"), "_handle_import"),
    (re.compile(r"^/api/semantic-search$"), "_handle_semantic_search"),
    (re.compile(r"^/api/namespaces$"), "_handle_namespace_create"),
    (re.compile(r"^/api/tenants$"), "_handle_tenant_create"),
    (re.compile(r"^/api/tenants/([^/]+)/promote$"), "_handle_tenant_promote"),
    (re.compile(r"^/api/rbac/roles$"), "_handle_rbac_role_create"),
    (re.compile(r"^/api/rbac/rules$"), "_handle_rbac_rule_add"),
    (re.compile(r"^/api/rbac/assign$"), "_handle_rbac_assign"),
    (re.compile(r"^/api/quotas$"), "_handle_quota_set"),
    (re.compile(r"^/api/graph/node$"), "_handle_graph_node_add"),
    (re.compile(r"^/api/graph/edge$"), "_handle_graph_edge_add"),
    (re.compile(r"^/api/collections$"), "_handle_collection_create"),
    (re.compile(r"^/api/points/batch$"), "_handle_points_batch"),
    (re.compile(r"^/api/snapshots$"), "_handle_snapshot_create"),
    (re.compile(r"^/api/snapshots/(\d+)/restore$"), "_handle_snapshot_restore"),
]

_DELETE_ROUTES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^/vectors/(\d+)$"), "_handle_vector_delete"),
    (re.compile(r"^/api/namespaces/([^/]+)$"), "_handle_namespace_delete"),
    (re.compile(r"^/api/tenants/([^/]+)$"), "_handle_tenant_delete"),
    (re.compile(r"^/api/rbac/roles/([^/]+)$"), "_handle_rbac_role_delete"),
    (re.compile(r"^/api/graph/node/(\d+)$"), "_handle_graph_node_remove"),
    (re.compile(r"^/api/graph/edge/(\d+)$"), "_handle_graph_edge_remove"),
    (re.compile(r"^/api/collections/([^/]+)$"), "_handle_collection_delete"),
    (re.compile(r"^/api/snapshots/(\d+)$"), "_handle_snapshot_delete"),
]


_PUBLIC_GET_PATHS = frozenset({"/health", "/openapi.json", "/docs"})
_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024


def _default_data_dir() -> str:
    """Directory that save/backup/restore paths are confined to by default."""
    return os.environ.get("GV_DASHBOARD_DATA_DIR") or os.path.join(
        os.path.expanduser("~"), ".gigavector", "dashboard")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _hit_json(hit: Any) -> dict[str, Any]:
    """JSON form of a search hit; ``index`` is None when the index type does not report one."""
    idx = getattr(hit, "id", -1)
    r: dict[str, Any] = {"distance": hit.distance,
                         "index": idx if isinstance(idx, int) and idx >= 0 else None}
    if hit.vector:
        r["data"] = hit.vector.data
        r["metadata"] = hit.vector.metadata
    return r


class _Handler(BaseHTTPRequestHandler):
    """Request handler - dispatches to the Database held by the server."""

    server: "_DashboardHTTPServer"

    # Silence default stderr logging
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    _CORS = {
        "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, X-API-Key, X-Collection",
        "Access-Control-Max-Age": "86400",
        "Vary": "Origin",
    }

    def _cors_headers(self) -> dict[str, str]:
        """CORS headers only for an Origin on the configured allowlist (same-origin needs none)."""
        origin = self.headers.get("Origin")
        if not origin or origin not in self.server.allowed_origins:
            return {}
        return {"Access-Control-Allow-Origin": origin, **self._CORS}

    def _authorized(self) -> bool:
        """Whether the request carries the dashboard bearer token (always true when auth is off)."""
        token = self.server.auth_token
        if not token:
            return True
        auth = self.headers.get("Authorization", "")
        supplied = auth[7:].strip() if auth[:7].lower() == "bearer " else self.headers.get("X-API-Key", "")
        return bool(supplied) and hmac.compare_digest(supplied.encode(), token.encode())

    def _require_auth(self) -> bool:
        if self._authorized():
            return True
        self.server.record_error()
        body = json.dumps({"error": "unauthorized",
                           "message": "Missing or invalid dashboard token"}).encode()
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("WWW-Authenticate", 'Bearer realm="gigavector-dashboard"')
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def _check_body_size(self) -> bool:
        """Reject a malformed or oversized Content-Length before reading any body."""
        raw = self.headers.get("Content-Length")
        if raw is None:
            return True
        try:
            length = int(raw)
        except ValueError:
            length = -1
        if length < 0:
            self._send_error_json(400, "invalid_request", "Invalid Content-Length")
            self.close_connection = True
            return False
        if length > self.server.max_body_bytes:
            self._send_error_json(413, "payload_too_large",
                                  f"Request body exceeds {self.server.max_body_bytes} bytes")
            self.close_connection = True
            return False
        return True

    def _confine_path(self, raw: Any) -> str:
        """Resolve @p raw inside the data directory; PermissionError when it escapes."""
        if not isinstance(raw, str) or not raw or "\x00" in raw:
            raise PermissionError("path must be a non-empty string")
        base = os.path.realpath(self.server.data_dir)
        candidate = os.path.realpath(os.path.join(base, raw))
        if candidate != base and not candidate.startswith(base + os.sep):
            raise PermissionError(f"path must stay inside the dashboard data directory ({base})")
        if candidate == base:
            raise PermissionError("path must name a file")
        return candidate

    def _send_forbidden_path(self, exc: Exception) -> None:
        self._send_error_json(403, "forbidden_path", str(exc))

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.server.record_traffic(sent_bytes=len(body))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_exception(self, error: str, exc: Exception) -> None:
        """Report @p exc: 400 for bad input (ValueError/TypeError/KeyError), 500 otherwise."""
        status = 400 if isinstance(exc, (ValueError, TypeError, KeyError)) else 500
        self._send_error_json(status, error, str(exc))

    def _send_error_json(self, status: int, error: str, message: str) -> None:
        self.server.record_error()
        self._send_json({"error": error, "message": message}, status=status)

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        length = max(0, min(length, self.server.max_body_bytes))
        payload = self.rfile.read(length) if length else b""
        self.server.record_traffic(received_bytes=len(payload))
        return payload

    def _parse_json_body(self) -> dict[str, Any] | None:
        raw = self._read_body()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    @property
    def _db(self) -> "Database":
        return self._get_active_db()

    def _get_active_db(self) -> "Database":
        collection = self.headers.get("X-Collection")
        if collection:
            mgr = self.server.get_collection_mgr()
            ns = mgr.get(collection)
            if ns is not None:
                return ns  # type: ignore[return-value]
        return self.server.db

    def _qs(self) -> dict[str, list[str]]:
        return parse_qs(urlparse(self.path).query)

    def _dispatch(self, routes: list[tuple[re.Pattern[str], str]]) -> bool:
        path = self.path.split("?")[0]
        for pattern, method_name in routes:
            m = pattern.match(path)
            if m:
                handler = getattr(self, method_name)
                with self.server.in_flight():
                    handler(*m.groups())
                return True
        return False

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.server.record_request()
        self.send_response(204)
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self.server.record_request()
        path = self.path.split("?")[0]
        if path.startswith("/dashboard"):
            return self._handle_static(path)
        if path not in _PUBLIC_GET_PATHS and not self._require_auth():
            return
        if self._dispatch(_GET_ROUTES):
            return
        self._send_error_json(404, "not_found", "Endpoint not found")

    def do_POST(self) -> None:  # noqa: N802
        self.server.record_request()
        if not self._require_auth() or not self._check_body_size():
            return
        if self._dispatch(_POST_ROUTES):
            return
        self._send_error_json(404, "not_found", "Endpoint not found")

    def do_PUT(self) -> None:  # noqa: N802
        self.do_POST()

    def do_DELETE(self) -> None:  # noqa: N802
        self.server.record_request()
        if not self._require_auth():
            return
        if self._dispatch(_DELETE_ROUTES):
            return
        self._send_error_json(404, "not_found", "Endpoint not found")

    def _handle_health(self) -> None:
        info: dict[str, Any] = {"status": "healthy"}
        if self._authorized():
            info["vector_count"] = self._db.live_count
            info["uptime_seconds"] = int(time.time() - self.server.start_time)
        self._send_json(info)

    def _handle_stats(self) -> None:
        stats = self._db.get_stats()
        total_requests, error_count, sent, recv = self.server.get_server_stats()
        self._send_json({
            "total_vectors": self._db.live_count,
            "dimension": self._db.dimension,
            "total_inserts": stats.total_inserts,
            "total_queries": stats.total_queries,
            "total_range_queries": stats.total_range_queries,
            "total_requests": total_requests,
            "error_count": error_count,
            "total_bytes_sent": sent,
            "total_bytes_received": recv,
            "uptime_seconds": int(time.time() - self.server.start_time),
        })

    def _handle_dashboard_info(self) -> None:
        from gigavector._core import IndexType
        idx_type = self._db._db.index_type
        try:
            idx_name = IndexType(idx_type).name
        except ValueError:
            idx_name = "UNKNOWN"
        self._send_json({
            "version": "0.8.6",
            "index_type": idx_name,
            "dimension": self._db.dimension,
            "vector_count": self._db.live_count,
        })

    def _handle_detailed_stats(self) -> None:
        try:
            stats = self._db.get_detailed_stats()
            self._send_json(stats)
        except Exception as e:
            self._send_exception("stats_failed", e)

    def _handle_profiler_run(self) -> None:
        """Run the nested e2e op profiler against a throwaway db and return the
        aggregated per-scope stats (inclusive/self/min/max time + allocator
        deltas) plus a flat span list for the flamegraph. Never touches the live
        collection.

        Query params: n, dim, queries, index (FLAT/HNSW/DISKANN/...)."""
        import random

        from gigavector._core import (
            Database,
            DistanceType,
            IndexType,
            allocator_stats,
        )

        from .profiler import Profiler, _s64

        qs = self._qs()
        n = min(max(int(qs.get("n", ["1000"])[0]), 1), 50000)
        dim = min(max(int(qs.get("dim", ["64"])[0]), 2), 2048)
        queries = min(max(int(qs.get("queries", ["200"])[0]), 1), 10000)
        try:
            itype = IndexType[qs.get("index", ["FLAT"])[0].upper()]
        except KeyError:
            itype = IndexType.FLAT

        tmp_path = None
        if itype in (IndexType.DISKANN, IndexType.IVFDISK):
            fd, tmp_path = tempfile.mkstemp(suffix=".gvprof")
            os.close(fd)
            os.remove(tmp_path)
            # Disk graphs insert one-at-a-time; keep the harness quick.
            n = min(n, 1500)

        try:
            db = Database.open(tmp_path, dim, itype)
        except Exception as e:
            self._send_exception("profiler_open_failed", e)
            return

        rng = random.Random(42)

        def vec() -> list[float]:
            return [rng.uniform(-0.5, 0.5) for _ in range(dim)]

        prof = Profiler(allocator_stats)
        errors: dict[str, str] = {}

        def loop(name: str, count: int, fn: Any) -> None:
            with prof.scope(name, ops=count):
                for i in range(count):
                    try:
                        fn(i)
                    except Exception as e:  # unsupported op for this index type
                        errors[name] = str(e)
                        break

        try:
            with prof.scope("e2e"):
                loop("add", n, lambda i: db.add_vector(vec(), {"bucket": "b%d" % (i % 8)}))
                with prof.scope("search"):
                    loop("knn", queries, lambda i: db.search(vec(), 10, DistanceType.EUCLIDEAN))
                    loop("knn_cosine", queries, lambda i: db.search(vec(), 10, DistanceType.COSINE))
                    loop("knn_filtered", queries,
                         lambda i: db.search(vec(), 10, DistanceType.EUCLIDEAN, filter_metadata=("bucket", "b3")))
                    loop("range", max(queries // 4, 1), lambda i: db.range_search(vec(), 5.0, 16))
                with prof.scope("mutate"):
                    loop("update", max(n // 4, 1), lambda i: db.update_vector(i, vec()))
                    loop("delete", max(n // 8, 1), lambda i: db.delete_vector(n // 2 + i))
                loop("compact", 1, lambda i: db.compact())
                with prof.scope("ab_test"):
                    try:
                        with prof.scope("ab_start"):
                            db.ab_test_start("profiler", IndexType.FLAT, 0.5)
                        loop("ab_search", queries, lambda i: db.ab_test_search(vec(), 10))
                        with prof.scope("ab_stop"):
                            db.ab_test_stop()
                    except Exception as e:
                        errors["ab_test"] = str(e)
        finally:
            try:
                db.close()
            except Exception:
                pass
            for suffix in ("", ".diskann", ".diskann.graph", ".wal"):
                if tmp_path:
                    try:
                        os.remove(tmp_path + suffix)
                    except OSError:
                        pass

        scopes = prof.scopes()
        for s in scopes:
            s["error"] = errors.get(s["name"])
        alloc = allocator_stats()
        alloc["live_bytes"] = _s64(alloc["live_bytes"])
        self._send_json({
            "params": {"index": itype.name, "n": n, "dim": dim, "queries": queries},
            "scopes": scopes,
            "spans": prof.spans(),
            "allocator": alloc,
        })

    def _handle_vectors_scroll(self) -> None:
        qs = self._qs()
        offset = int(qs.get("offset", ["0"])[0])
        limit = int(qs.get("limit", ["200"])[0])
        limit = min(limit, 500)

        total = self._db.count
        end = min(offset + limit, total)
        db = self._db
        vectors = []
        for i in range(offset, end):
            if db.is_deleted(i):
                continue
            try:
                vec = db.get_vector(i)
            except Exception:
                continue
            if vec is not None:
                vectors.append({"index": i, "data": vec})
        self._send_json({
            "vectors": vectors,
            "total": total,
            "live": db.live_count,
            "offset": offset,
            "limit": limit,
        })

    def _handle_vector_get(self, vid: str) -> None:
        vid_int = int(vid)
        vec = None if self._db.is_deleted(vid_int) else self._db.get_vector(vid_int)
        if vec is None:
            return self._send_error_json(404, "not_found", "Vector not found")
        self._send_json({"index": vid_int, "data": vec})

    def _handle_vector_delete(self, vid: str) -> None:
        vid_int = int(vid)
        try:
            self._db.delete_vector(vid_int)
            self._send_json({"success": True, "deleted_index": vid_int})
        except (RuntimeError, IndexError):
            self._send_error_json(404, "not_found", "Vector not found or already deleted")

    def _compute_shard_routing(self, shard_key: Any) -> dict[str, Any] | None:
        if shard_key is None:
            return None
        try:
            shard_mgr = self.server.get_shard_mgr()
            shard_id = shard_mgr.get_shard_for_vector(hash(str(shard_key)) % (2**31))
            return {"shard_key": shard_key, "routed_to_shard": shard_id}
        except Exception:
            return {"shard_key": shard_key, "routed_to_shard": -1}

    def _handle_vectors_post(self) -> None:
        body = self._parse_json_body()
        if body is None:
            return self._send_error_json(400, "invalid_json", "Invalid or missing JSON body")

        data = body.get("data")
        metadata = body.get("metadata")
        if not isinstance(data, list):
            return self._send_error_json(400, "invalid_request", "Missing 'data' array")

        shard_info = self._compute_shard_routing(body.get("shard_key"))

        try:
            self._get_active_db().add_vector(data, metadata=metadata)
            resp: dict[str, Any] = {"success": True, "inserted": 1}
            if shard_info:
                resp["shard_routing"] = shard_info
            self._send_json(resp, status=201)
        except Exception as e:
            self._send_exception("insert_failed", e)

    def _handle_search(self) -> None:
        body = self._parse_json_body()
        if body is None:
            return self._send_error_json(400, "invalid_json", "Invalid or missing JSON body")

        query = body.get("query")
        if not isinstance(query, list):
            return self._send_error_json(400, "invalid_request", "Missing 'query' array")

        k = int(body.get("k", 10))

        from gigavector._core import DistanceType, IndexType
        dist_name = body.get("distance", "euclidean").upper()
        try:
            distance = DistanceType[dist_name]
        except KeyError:
            distance = DistanceType.EUCLIDEAN

        filter_meta = None
        filt = body.get("filter")
        if isinstance(filt, dict) and "key" in filt and "value" in filt:
            filter_meta = (str(filt["key"]), str(filt["value"]))

        oversampling_factor = body.get("oversampling_factor")
        shard_info = self._compute_shard_routing(body.get("shard_key"))

        try:
            db = self.server.db
            if oversampling_factor is not None and hasattr(db, '_db'):
                try:
                    idx_type = db._db.index_type
                    if idx_type == int(IndexType.IVFPQ):
                        rerank_top = int(k * float(oversampling_factor))
                        hits = db.search_ivfpq_opts(query, k, distance=distance, rerank_top=rerank_top)
                        results = [_hit_json(h) for h in hits]
                        resp: dict[str, Any] = {"results": results, "count": len(results)}
                        if shard_info:
                            resp["shard_routing"] = shard_info
                        self._send_json(resp)
                        return
                except Exception:
                    pass  # Fall through to normal search

            kwargs: dict[str, Any] = {"k": k, "distance": distance}
            if filter_meta:
                kwargs["filter_metadata"] = filter_meta
            hits = self._get_active_db().search(query, **kwargs)
            results = [_hit_json(h) for h in hits]
            resp2: dict[str, Any] = {"results": results, "count": len(results)}
            if shard_info:
                resp2["shard_routing"] = shard_info
            self._send_json(resp2)
        except Exception as e:
            self._send_exception("search_failed", e)

    def _handle_search_range(self) -> None:
        body = self._parse_json_body()
        if body is None:
            return self._send_error_json(400, "invalid_json", "Invalid or missing JSON body")

        query = body.get("query")
        if not isinstance(query, list):
            return self._send_error_json(400, "invalid_request", "Missing 'query' array")

        radius = float(body.get("radius", 1.0))
        max_results = int(body.get("max_results", 100))
        from gigavector._core import DistanceType
        dist_name = body.get("distance", "euclidean").upper()
        try:
            distance = DistanceType[dist_name]
        except KeyError:
            distance = DistanceType.EUCLIDEAN

        try:
            hits = self._db.range_search(query, radius=radius, max_results=max_results, distance=distance)
            results = [_hit_json(h) for h in hits]
            self._send_json({"results": results, "count": len(results)})
        except Exception as e:
            self._send_exception("search_failed", e)

    def _handle_compact(self) -> None:
        try:
            self._db.compact()
            self._send_json({"success": True, "message": "Compaction completed"})
        except Exception as e:
            self._send_exception("compact_failed", e)

    def _handle_save(self) -> None:
        try:
            body = self._parse_json_body()
            raw = body.get("path") if body else None
            path = self._confine_path(raw) if raw is not None else None
        except PermissionError as e:
            return self._send_forbidden_path(e)
        try:
            self._db.save(path)
            self._send_json({"success": True, "message": "Database saved",
                             **({"path": path} if path else {})})
        except Exception as e:
            self._send_error_json(500, "save_failed",
                "In-memory database requires a path. Send {\"path\":\"db.gvdb\"} (relative to the data directory) or use Backup instead."
                if "failed" in str(e).lower() else str(e))

    def _handle_sql_execute(self) -> None:
        body = self._parse_json_body()
        if not body or "query" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'query'")
        engine = self.server.get_sql_engine()
        try:
            result = engine.execute(body["query"])
            columns = list(result.column_names or [])
            if not columns:
                columns = ["index", "distance", "metadata"]

            def _value_for(col: str, i: int) -> Any:
                key = col.lower()
                if result.column_values and i < len(result.column_values):
                    if col in columns:
                        col_idx = columns.index(col)
                        if col_idx < len(result.column_values[i]):
                            val = result.column_values[i][col_idx]
                            if key not in {"metadata", "metadata_json"}:
                                if key in {"index", "id", "count", "deleted_count", "updated_count"}:
                                    try:
                                        return int(val)
                                    except (TypeError, ValueError):
                                        return val
                                if key in {"distance", "score"}:
                                    try:
                                        return float(val)
                                    except (TypeError, ValueError):
                                        return val
                            return val
                if key in {"index", "id", "count", "deleted_count", "updated_count"}:
                    return result.indices[i] if i < len(result.indices) else None
                if key in {"distance", "score"}:
                    return result.distances[i] if i < len(result.distances) else None
                if key in {"metadata", "metadata_json"}:
                    return result.metadata_jsons[i] if i < len(result.metadata_jsons) else None
                if i < len(result.metadata_jsons):
                    return result.metadata_jsons[i]
                if i < len(result.distances):
                    return result.distances[i]
                if i < len(result.indices):
                    return result.indices[i]
                return None

            rows: list[dict[str, Any]] = []
            for i in range(result.row_count):
                row: dict[str, Any] = {}
                for col in columns:
                    row[col] = _value_for(col, i)
                rows.append(row)

            self._send_json({
                "columns": columns,
                "rows": rows,
                "row_count": result.row_count,
            })
        except Exception as e:
            self._send_error_json(400, "sql_error", str(e))

    def _handle_sql_explain(self) -> None:
        body = self._parse_json_body()
        if not body or "query" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'query'")
        engine = self.server.get_sql_engine()
        try:
            plan = engine.explain(body["query"])
            self._send_json({"plan": plan})
        except Exception as e:
            self._send_error_json(400, "sql_error", str(e))

    def _handle_backup_create(self) -> None:
        from gigavector._core import backup_create
        body = self._parse_json_body() or {}
        try:
            path = self._confine_path(body.get("path") or f"gv_backup_{int(time.time())}.gvb")
            os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        except PermissionError as e:
            return self._send_forbidden_path(e)
        try:
            result = backup_create(self._db, path)
            if not result.success:
                return self._send_error_json(
                    500,
                    "backup_failed",
                    f"Backup creation failed for path '{path}'",
                )
            self._send_json({
                "success": result.success,
                "path": path,
                "bytes_processed": result.bytes_processed,
                "vectors_processed": result.vectors_processed,
                "elapsed_seconds": result.elapsed_seconds,
            })
        except Exception as e:
            self._send_exception("backup_failed", e)

    def _handle_backup_header(self) -> None:
        from gigavector._core import backup_read_header
        qs = self._qs()
        path = qs.get("path", [""])[0]
        if not path:
            return self._send_error_json(400, "invalid_request", "Missing 'path' query parameter")
        try:
            path = self._confine_path(path)
        except PermissionError as e:
            return self._send_forbidden_path(e)
        if not os.path.isfile(path):
            return self._send_error_json(404, "not_found", f"No backup file at {path}")
        try:
            hdr = backup_read_header(path)
            self._send_json({
                "version": hdr.version,
                "flags": hdr.flags,
                "created_at": hdr.created_at,
                "vector_count": hdr.vector_count,
                "dimension": hdr.dimension,
                "index_type": hdr.index_type,
                "original_size": hdr.original_size,
                "compressed_size": hdr.compressed_size,
            })
        except Exception as e:
            self._send_error_json(400, "header_failed", str(e))

    def _handle_backup_restore(self) -> None:
        from gigavector._core import backup_restore_to_db
        body = self._parse_json_body()
        if not body or "path" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'path'")
        try:
            path = self._confine_path(body["path"])
        except PermissionError as e:
            return self._send_forbidden_path(e)
        if not os.path.isfile(path):
            return self._send_error_json(404, "not_found", f"No backup file at {path}")
        try:
            new_db = backup_restore_to_db(path)
            self.server.swap_db(new_db)
            self._send_json({"success": True, "vector_count": new_db.live_count, "dimension": new_db.dimension})
        except Exception as e:
            self._send_exception("restore_failed", e)

    def _handle_import(self) -> None:
        body = self._parse_json_body()
        if not body or "vectors" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'vectors' array")
        vectors = body["vectors"]
        if not isinstance(vectors, list):
            return self._send_error_json(400, "invalid_request", "'vectors' must be an array")
        batch_data: list[list[float]] = []
        errors = 0
        db = self._db
        for v in vectors:
            data = v.get("data") if isinstance(v, dict) else v
            if not isinstance(data, list):
                errors += 1
                continue
            batch_data.append(data)
        inserted = 0
        if batch_data:
            try:
                db.add_vectors(batch_data)
                inserted = len(batch_data)
            except Exception:
                for data in batch_data:
                    try:
                        db.add_vector(data)
                        inserted += 1
                    except Exception:
                        errors += 1
        self._send_json({"inserted": inserted, "errors": errors, "total": len(vectors)})

    def _handle_semantic_search(self) -> None:
        body = self._parse_json_body()
        if not body or "text" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'text'")
        from gigavector._core import AutoEmbedConfig, AutoEmbedProvider, AutoEmbedder, DistanceType
        try:
            provider_name = body.get("provider", "openai").upper()
            try:
                provider = AutoEmbedProvider[provider_name]
            except KeyError:
                return self._send_error_json(
                    400, "invalid_provider", f"Unknown provider: {body.get('provider')}"
                )
            if provider == AutoEmbedProvider.GOOGLE:
                default_model = "text-embedding-004"
                default_dim = 768
            else:
                default_model = "text-embedding-3-small"
                default_dim = self._db.dimension
            api_key = body.get("api_key", "")
            if not api_key and self.server.auth_token:
                if provider == AutoEmbedProvider.GOOGLE:
                    api_key = os.environ.get("GOOGLE_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")
                elif provider == AutoEmbedProvider.OPENAI:
                    api_key = os.environ.get("OPENAI_API_KEY", "")
            config = AutoEmbedConfig(
                provider=provider,
                api_key=api_key,
                model_name=body.get("model_name", default_model),
                dimension=int(body.get("dimension", default_dim)),
            )
            embedder = AutoEmbedder(config)
            try:
                embedding = embedder.embed_text(body["text"])
            finally:
                embedder.close()
            k = int(body.get("k", 10))
            dist_name = body.get("distance", "cosine").upper()
            try:
                distance = DistanceType[dist_name]
            except KeyError:
                distance = DistanceType.COSINE
            hits = self._db.search(embedding, k=k, distance=distance)
            results = [_hit_json(h) for h in hits]
            self._send_json({"results": results, "count": len(results), "embedding_dim": len(embedding)})
        except Exception as e:
            self._send_exception("semantic_search_failed", e)

    def _handle_namespaces_list(self) -> None:
        mgr = self.server.get_namespace_mgr()
        try:
            names = mgr.list()
            self._send_json({"namespaces": names, "count": len(names)})
        except Exception as e:
            self._send_exception("namespace_error", e)

    def _handle_namespace_create(self) -> None:
        body = self._parse_json_body()
        if not body or "name" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'name'")
        from gigavector._core import NamespaceConfig, NSIndexType
        mgr = self.server.get_namespace_mgr()
        if mgr.exists(str(body["name"])):
            return self._send_error_json(409, "namespace_exists", f"Namespace '{body['name']}' already exists")
        try:
            idx_str = body.get("index_type", "HNSW").upper()
            try:
                idx_type = NSIndexType[idx_str]
            except KeyError:
                idx_type = NSIndexType.HNSW
            config = NamespaceConfig(
                name=body["name"],
                dimension=int(body.get("dimension", self._db.dimension)),
                index_type=idx_type,
                max_vectors=int(body.get("max_vectors", 0)),
            )
            mgr.create(config)
            self._send_json({"success": True, "name": body["name"]}, status=201)
        except Exception as e:
            self._send_error_json(400, "namespace_error", str(e))

    def _handle_namespace_delete(self, name: str) -> None:
        mgr = self.server.get_namespace_mgr()
        try:
            mgr.delete(name)
            self._send_json({"success": True, "deleted": name})
        except Exception as e:
            self._send_error_json(400, "namespace_error", str(e))

    def _handle_namespace_info(self, name: str) -> None:
        mgr = self.server.get_namespace_mgr()
        try:
            ns = mgr.get(name)
            if ns is None:
                return self._send_error_json(404, "not_found", f"Namespace '{name}' not found")
            info = ns.get_info()
            self._send_json({
                "name": info.name,
                "dimension": info.dimension,
                "index_type": info.index_type,
                "vector_count": info.vector_count,
                "memory_bytes": info.memory_bytes,
                "created_at": info.created_at,
                "last_modified": info.last_modified,
            })
        except Exception as e:
            self._send_exception("namespace_error", e)

    def _handle_tenants_list(self) -> None:
        mgr = self.server.get_tiered_mgr()
        try:
            count = mgr.tenant_count
            self._send_json({"tenant_count": count})
        except Exception as e:
            self._send_exception("tenant_error", e)

    def _handle_tenant_create(self) -> None:
        body = self._parse_json_body()
        if not body or "tenant_id" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'tenant_id'")
        from gigavector._core import TenantTier
        mgr = self.server.get_tiered_mgr()
        try:
            tier_name = body.get("tier", "SHARED").upper()
            try:
                tier = TenantTier[tier_name]
            except KeyError:
                tier = TenantTier.SHARED
            mgr.add_tenant(body["tenant_id"], tier)
            self._send_json({"success": True, "tenant_id": body["tenant_id"], "tier": tier.name}, status=201)
        except Exception as e:
            self._send_error_json(400, "tenant_error", str(e))

    def _handle_tenant_delete(self, tenant_id: str) -> None:
        mgr = self.server.get_tiered_mgr()
        try:
            mgr.remove_tenant(tenant_id)
            self._send_json({"success": True, "deleted": tenant_id})
        except Exception as e:
            self._send_error_json(400, "tenant_error", str(e))

    def _handle_tenant_info(self, tenant_id: str) -> None:
        mgr = self.server.get_tiered_mgr()
        try:
            info = mgr.get_info(tenant_id)
            self._send_json({
                "tenant_id": info.tenant_id,
                "tier": info.tier.name if hasattr(info.tier, "name") else str(info.tier),
                "vector_count": info.vector_count,
                "memory_bytes": info.memory_bytes,
                "created_at": info.created_at,
                "last_active": info.last_active,
                "qps_avg": info.qps_avg,
            })
        except Exception as e:
            self._send_error_json(400, "tenant_error", str(e))

    def _handle_tenant_promote(self, tenant_id: str) -> None:
        body = self._parse_json_body()
        if not body or "tier" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'tier'")
        from gigavector._core import TenantTier
        mgr = self.server.get_tiered_mgr()
        try:
            tier_name = body["tier"].upper()
            tier = TenantTier[tier_name]
            mgr.promote(tenant_id, tier)
            self._send_json({"success": True, "tenant_id": tenant_id, "new_tier": tier.name})
        except Exception as e:
            self._send_error_json(400, "tenant_error", str(e))

    def _handle_rbac_role_create(self) -> None:
        body = self._parse_json_body()
        if not body or "name" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'name'")
        mgr = self.server.get_rbac_mgr()
        try:
            mgr.create_role(body["name"])
            self._send_json({"success": True, "role": body["name"]}, status=201)
        except Exception as e:
            self._send_error_json(400, "rbac_error", str(e))

    def _handle_rbac_role_delete(self, name: str) -> None:
        mgr = self.server.get_rbac_mgr()
        try:
            mgr.delete_role(name)
            self._send_json({"success": True, "deleted": name})
        except Exception as e:
            self._send_error_json(400, "rbac_error", str(e))

    def _handle_rbac_rule_add(self) -> None:
        body = self._parse_json_body()
        if not body or "role" not in body or "resource" not in body or "permissions" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'role', 'resource', or 'permissions'")
        mgr = self.server.get_rbac_mgr()
        try:
            mgr.add_rule(body["role"], body["resource"], int(body["permissions"]))
            self._send_json({"success": True})
        except Exception as e:
            self._send_error_json(400, "rbac_error", str(e))

    def _handle_rbac_assign(self) -> None:
        body = self._parse_json_body()
        if not body or "user_id" not in body or "role" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'user_id' or 'role'")
        mgr = self.server.get_rbac_mgr()
        try:
            mgr.assign_role(body["user_id"], body["role"])
            self._send_json({"success": True})
        except Exception as e:
            self._send_error_json(400, "rbac_error", str(e))

    def _handle_quota_set(self) -> None:
        body = self._parse_json_body()
        if not body or "tenant_id" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'tenant_id'")
        from gigavector._core import QuotaConfig
        mgr = self.server.get_quota_mgr()
        try:
            config = QuotaConfig(
                max_vectors=int(body.get("max_vectors", 0)),
                max_memory_bytes=int(body.get("max_memory_bytes", 0)),
                max_qps=float(body.get("max_qps", 0.0)),
                max_ips=float(body.get("max_ips", 0.0)),
                max_storage_bytes=int(body.get("max_storage_bytes", 0)),
                max_collections=int(body.get("max_collections", 0)),
            )
            mgr.set_quota(body["tenant_id"], config)
            self._send_json({"success": True})
        except Exception as e:
            self._send_error_json(400, "quota_error", str(e))

    def _handle_quota_get(self, tenant_id: str) -> None:
        mgr = self.server.get_quota_mgr()
        try:
            usage = mgr.get_usage(tenant_id)
            self._send_json({
                "tenant_id": tenant_id,
                "vectors_used": usage.vectors_used if hasattr(usage, "vectors_used") else 0,
                "memory_used": usage.memory_used if hasattr(usage, "memory_used") else 0,
            })
        except Exception as e:
            self._send_error_json(400, "quota_error", str(e))

    def _handle_graph_stats(self) -> None:
        gdb = self.server.get_graph_db()
        self._send_json({"node_count": gdb.node_count, "edge_count": gdb.edge_count})

    def _handle_graph_node_add(self) -> None:
        body = self._parse_json_body()
        if not body or "label" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'label'")
        gdb = self.server.get_graph_db()
        try:
            nid = gdb.add_node(body["label"])
            props = body.get("properties", {})
            for pk, pv in props.items():
                gdb.set_node_prop(nid, pk, str(pv))
            self._send_json({"id": nid, "label": body["label"]}, status=201)
        except Exception as e:
            self._send_exception("graph_error", e)

    def _handle_graph_node_get(self, nid: str) -> None:
        gdb = self.server.get_graph_db()
        nid_int = int(nid)
        try:
            label = gdb.get_node_label(nid_int)
            if label is None:
                return self._send_error_json(404, "not_found", "Node not found")
            neighbors = gdb.get_neighbors(nid_int)
            self._send_json({
                "id": nid_int, "label": label,
                "degree": gdb.degree(nid_int),
                "neighbors": neighbors[:50],
            })
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    def _handle_graph_node_remove(self, nid: str) -> None:
        gdb = self.server.get_graph_db()
        try:
            gdb.remove_node(int(nid))
            self._send_json({"success": True})
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    def _handle_graph_edge_add(self) -> None:
        body = self._parse_json_body()
        if not body or "source" not in body or "target" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'source' or 'target'")
        gdb = self.server.get_graph_db()
        try:
            eid = gdb.add_edge(
                int(body["source"]), int(body["target"]),
                body.get("label", ""),
                float(body.get("weight", 1.0)),
            )
            self._send_json({"id": eid}, status=201)
        except Exception as e:
            self._send_exception("graph_error", e)

    def _handle_graph_edge_remove(self, eid: str) -> None:
        gdb = self.server.get_graph_db()
        try:
            gdb.remove_edge(int(eid))
            self._send_json({"success": True})
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    def _handle_graph_edges_get(self, nid: str) -> None:
        gdb = self.server.get_graph_db()
        nid_int = int(nid)
        try:
            out_ids = gdb.get_edges_out(nid_int)
            edges = []
            for eid in out_ids[:100]:
                info = gdb.get_edge(eid)
                if info:
                    edges.append(info)
            self._send_json({"node_id": nid_int, "edges": edges})
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    _GRAPH_VIEW_MAX_NODES = 300

    def _handle_graph_all(self) -> None:
        """Whole graph for the explorer, capped at _GRAPH_VIEW_MAX_NODES nodes."""
        gdb = self.server.get_graph_db()
        try:
            total = gdb.node_count
            ids = sorted(gdb.all_node_ids(max_count=total + 64))[: self._GRAPH_VIEW_MAX_NODES]
            shown = set(ids)
            nodes = [{"id": nid, "label": gdb.get_node_label(nid) or ""} for nid in ids]
            edges = []
            for nid in ids:
                for eid in gdb.get_edges_out(nid, max_count=256):
                    e = gdb.get_edge(eid)
                    if e and e["target_id"] in shown:
                        edges.append({"id": eid, "source": nid, "target": e["target_id"],
                                      "label": e["label"] or ""})
            self._send_json({"nodes": nodes, "edges": edges, "total_nodes": total,
                             "total_edges": gdb.edge_count, "truncated": total > len(ids)})
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    def _handle_graph_bfs(self) -> None:
        qs = self._qs()
        start = int(qs.get("start", ["0"])[0])
        max_depth = int(qs.get("max_depth", ["5"])[0])
        gdb = self.server.get_graph_db()
        try:
            visited = gdb.bfs(start, max_depth=max_depth, max_count=200)
            nodes = []
            for nid in visited:
                label = gdb.get_node_label(nid)
                nodes.append({"id": nid, "label": label or ""})
            edges = []
            seen = set(visited)
            for nid in visited:
                for nb in gdb.get_neighbors(nid, max_count=50):
                    if nb in seen and nid < nb:
                        edges.append({"source": nid, "target": nb})
            self._send_json({"nodes": nodes, "edges": edges})
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    def _handle_graph_shortest_path(self) -> None:
        qs = self._qs()
        from_id = int(qs.get("from", ["0"])[0])
        to_id = int(qs.get("to", ["0"])[0])
        gdb = self.server.get_graph_db()
        try:
            path = gdb.shortest_path(from_id, to_id)
            if path is None:
                return self._send_json({"path": None, "message": "No path found"})
            self._send_json({
                "node_ids": path.node_ids,
                "edge_ids": path.edge_ids,
                "total_weight": path.total_weight,
            })
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    def _handle_graph_pagerank(self, nid: str) -> None:
        gdb = self.server.get_graph_db()
        try:
            rank = gdb.pagerank(int(nid))
            self._send_json({"node_id": int(nid), "pagerank": rank})
        except Exception as e:
            self._send_error_json(400, "graph_error", str(e))

    def _handle_collections_list(self) -> None:
        mgr = self.server.get_collection_mgr()
        try:
            names = mgr.list()
            collections = []
            for name in names:
                info = mgr.get_info(name)
                if info:
                    collections.append({
                        "name": info.name,
                        "dimension": info.dimension,
                        "index_type": info.index_type,
                        "vector_count": info.vector_count,
                        "memory_bytes": info.memory_bytes,
                    })
            self._send_json({"collections": collections, "count": len(collections)})
        except Exception as e:
            self._send_exception("collection_error", e)

    def _handle_collection_get(self, name: str) -> None:
        mgr = self.server.get_collection_mgr()
        try:
            info = mgr.get_info(name)
            if info is None:
                return self._send_error_json(404, "not_found", f"Collection '{name}' not found")
            self._send_json({
                "name": info.name,
                "dimension": info.dimension,
                "index_type": info.index_type,
                "vector_count": info.vector_count,
                "memory_bytes": info.memory_bytes,
                "created_at": info.created_at,
                "last_modified": info.last_modified,
            })
        except Exception as e:
            self._send_exception("collection_error", e)

    def _handle_collection_create(self) -> None:
        body = self._parse_json_body()
        if not body or "name" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'name'")
        from gigavector._core import CollectionConfig
        mgr = self.server.get_collection_mgr()
        try:
            config = CollectionConfig(
                name=body["name"],
                dimension=int(body.get("dimension", self.server.db.dimension)),
                index_type=body.get("index_type", "HNSW").upper(),
                max_vectors=int(body.get("max_vectors", 0)),
            )
            mgr.create(config)
            self._send_json({"success": True, "name": body["name"]}, status=201)
        except Exception as e:
            self._send_error_json(400, "collection_error", str(e))

    def _handle_collection_delete(self, name: str) -> None:
        mgr = self.server.get_collection_mgr()
        try:
            mgr.delete(name)
            self._send_json({"success": True, "deleted": name})
        except Exception as e:
            self._send_error_json(400, "collection_error", str(e))

    def _handle_points_batch(self) -> None:
        body = self._parse_json_body()
        if not body or "ids" not in body:
            return self._send_error_json(400, "invalid_request", "Missing 'ids' array")
        ids = body["ids"]
        if not isinstance(ids, list):
            return self._send_error_json(400, "invalid_request", "'ids' must be an array")
        if len(ids) > 1000:
            return self._send_error_json(400, "invalid_request", "Maximum 1000 IDs per request")
        db = self._get_active_db()
        points = []
        for vid in ids:
            try:
                vid_int = int(vid)
                vec = db.get_vector(vid_int)
                points.append({"id": vid_int, "vector": vec})
            except Exception:
                points.append({"id": vid, "vector": None})
        self._send_json({"points": points, "count": len(points)})

    def _handle_cluster_info(self) -> None:
        if self.server._cluster is None:
            db = self._get_active_db()
            self._send_json({
                "mode": "standalone",
                "local_node": {"node_id": "local", "address": f"{self.server.server_address[0]}:{self.server.server_address[1]}",
                               "role": "DATA", "state": "ACTIVE"},
                "total_nodes": 1,
                "active_nodes": 1,
                "total_shards": 1,
                "total_vectors": db.live_count,
                "healthy": True,
            })
            return
        try:
            cluster = self.server.get_cluster()
            local = cluster.get_local_node()
            stats = cluster.get_stats()
            self._send_json({
                "local_node": {
                    "node_id": local.node_id,
                    "address": local.address,
                    "role": local.role.name if hasattr(local.role, "name") else str(local.role),
                    "state": local.state.name if hasattr(local.state, "name") else str(local.state),
                },
                "total_nodes": stats.total_nodes,
                "active_nodes": stats.active_nodes,
                "total_shards": stats.total_shards,
                "total_vectors": stats.total_vectors,
                "healthy": cluster.is_healthy(),
            })
        except Exception as e:
            self._send_exception("cluster_error", e)

    def _handle_cluster_shards(self) -> None:
        if self.server._shard_mgr is None:
            self._send_json({"mode": "standalone", "shards": [], "count": 0})
            return
        try:
            shard_mgr = self.server.get_shard_mgr()
            shards = shard_mgr.list_shards()
            result = []
            for s in shards:
                result.append({
                    "shard_id": s.shard_id,
                    "node_address": s.node_address,
                    "state": s.state.name if hasattr(s.state, "name") else str(s.state),
                    "vector_count": s.vector_count,
                    "replica_count": s.replica_count,
                })
            self._send_json({"shards": result, "count": len(result)})
        except Exception as e:
            self._send_exception("shard_error", e)

    def _handle_snapshots_list(self) -> None:
        try:
            mgr = self.server.get_snapshot_mgr()
            snapshots = mgr.list_snapshots()
            result = []
            for s in snapshots:
                result.append({
                    "snapshot_id": s.snapshot_id,
                    "timestamp_us": s.timestamp_us,
                    "vector_count": s.vector_count,
                    "label": s.label,
                })
            self._send_json({"snapshots": result, "count": len(result)})
        except Exception as e:
            self._send_exception("snapshot_error", e)

    def _handle_snapshot_create(self) -> None:
        body = self._parse_json_body() or {}
        label = body.get("label", "")
        try:
            mgr = self.server.get_snapshot_mgr()
            db = self.server.db
            total = db.count
            dim = db.dimension
            vectors = []
            for i in range(min(total, 10000)):
                vec = db.get_vector(i)
                if vec is not None:
                    vectors.append(vec)
            sid = mgr.create_snapshot(vectors, dim, label=label)
            self._send_json({"success": True, "snapshot_id": sid, "vector_count": len(vectors)}, status=201)
        except Exception as e:
            self._send_exception("snapshot_error", e)

    def _handle_snapshot_restore(self, snapshot_id: str) -> None:
        try:
            mgr = self.server.get_snapshot_mgr()
            vectors = mgr.open_snapshot(int(snapshot_id))
            db = self.server.db
            inserted = 0
            for vec in vectors:
                try:
                    db.add_vector(vec)
                    inserted += 1
                except Exception:
                    pass
            self._send_json({"success": True, "snapshot_id": int(snapshot_id),
                             "vectors_restored": inserted})
        except Exception as e:
            self._send_exception("snapshot_error", e)

    def _handle_snapshot_delete(self, snapshot_id: str) -> None:
        try:
            mgr = self.server.get_snapshot_mgr()
            mgr.delete_snapshot(int(snapshot_id))
            self._send_json({"success": True, "deleted": int(snapshot_id)})
        except Exception as e:
            self._send_error_json(400, "snapshot_error", str(e))

    def _handle_schema_get(self) -> None:
        try:
            schema = self.server.get_schema()
            raw_json = schema.to_json()
            import json as _json
            try:
                parsed = _json.loads(raw_json)
            except Exception:
                parsed = {}
            fields = []
            if isinstance(parsed, dict):
                for fname, finfo in parsed.items():
                    if isinstance(finfo, dict):
                        fields.append({
                            "name": fname,
                            "type": finfo.get("type", "unknown"),
                            "required": finfo.get("required", False),
                            "indexed": finfo.get("indexed", False),
                        })
            self._send_json({"fields": fields, "field_count": schema.field_count, "raw": parsed})
        except Exception as e:
            self._send_exception("schema_error", e)

    def _handle_openapi_json(self) -> None:
        spec = _build_openapi_spec()
        self._send_json(spec)

    def _handle_swagger_ui(self) -> None:
        html = _SWAGGER_HTML
        body = html.encode()
        self.server.record_traffic(sent_bytes=len(body))
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    _static_cache: dict[str, tuple[int, str, bytes]] = {}

    def _handle_static(self, url_path: str) -> None:
        rel = url_path[len("/dashboard"):]
        if not rel or rel == "/":
            rel = "index.html"
        elif rel.startswith("/"):
            rel = rel[1:]

        rel_norm = rel.replace("\\", "/").lstrip("/")

        from gigavector.dashboard import get_static_dir

        static_dir = os.path.realpath(get_static_dir())

        filepath = os.path.realpath(os.path.join(static_dir, rel_norm))

        # Final path-traversal safety net.
        if not filepath.startswith(static_dir + os.sep) and filepath != static_dir:
            return self._send_error_json(403, "forbidden", "Path traversal not allowed")

        try:
            mtime = os.stat(filepath).st_mtime_ns
        except OSError:
            return self._send_error_json(404, "not_found", "File not found")
        cached = _Handler._static_cache.get(rel_norm)
        if cached is not None and cached[0] == mtime:
            _, mime, data = cached
        else:
            if not os.path.isfile(filepath):
                return self._send_error_json(404, "not_found", "File not found")
            mime, _ = mimetypes.guess_type(filepath)
            if mime is None:
                mime = "application/octet-stream"
            with open(filepath, "rb") as f:
                data = f.read()
            _Handler._static_cache[rel_norm] = (mtime, mime, data)

        self.send_response(200)
        self.send_header("Content-Type", mime)
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.server.record_traffic(sent_bytes=len(data))


_ROUTE_METADATA: dict[str, dict[str, Any]] = {
    "GET /health": {
        "summary": "Health check",
        "tags": ["System"],
        "responses": {"200": {"description": "Server health status", "content": {"application/json": {"schema": {"type": "object", "properties": {"status": {"type": "string"}, "vector_count": {"type": "integer"}}}}}}},
    },
    "GET /stats": {
        "summary": "Database statistics",
        "tags": ["System"],
        "responses": {"200": {"description": "Aggregate stats"}},
    },
    "GET /api/dashboard/info": {
        "summary": "Dashboard info",
        "tags": ["System"],
        "responses": {"200": {"description": "Version, index type, dimension, count"}},
    },
    "GET /api/collections": {
        "summary": "List all collections",
        "tags": ["Collections"],
        "responses": {"200": {"description": "List of collections"}},
    },
    "GET /api/collections/{name}": {
        "summary": "Get collection info",
        "tags": ["Collections"],
        "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
        "responses": {"200": {"description": "Collection details"}, "404": {"description": "Not found"}},
    },
    "POST /api/collections": {
        "summary": "Create a collection",
        "tags": ["Collections"],
        "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}, "dimension": {"type": "integer"}, "index_type": {"type": "string"}, "max_vectors": {"type": "integer"}}}}}},
        "responses": {"201": {"description": "Collection created"}, "400": {"description": "Invalid request"}},
    },
    "DELETE /api/collections/{name}": {
        "summary": "Delete a collection",
        "tags": ["Collections"],
        "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
        "responses": {"200": {"description": "Collection deleted"}},
    },
    "POST /vectors": {
        "summary": "Add a vector",
        "tags": ["Vectors"],
        "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["data"], "properties": {"data": {"type": "array", "items": {"type": "number"}}, "metadata": {"type": "object"}, "shard_key": {"type": "string"}}}}}},
        "responses": {"201": {"description": "Vector inserted"}},
    },
    "GET /vectors/{id}": {
        "summary": "Get a vector by ID",
        "tags": ["Vectors"],
        "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
        "responses": {"200": {"description": "Vector data"}, "404": {"description": "Not found"}},
    },
    "DELETE /vectors/{id}": {
        "summary": "Delete a vector",
        "tags": ["Vectors"],
        "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
        "responses": {"200": {"description": "Vector deleted"}},
    },
    "GET /vectors/scroll": {
        "summary": "Scroll through vectors",
        "tags": ["Vectors"],
        "parameters": [
            {"name": "offset", "in": "query", "schema": {"type": "integer", "default": 0}},
            {"name": "limit", "in": "query", "schema": {"type": "integer", "default": 200}},
        ],
        "responses": {"200": {"description": "Paginated vector list"}},
    },
    "POST /api/points/batch": {
        "summary": "Batch retrieve points by IDs",
        "tags": ["Vectors"],
        "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["ids"], "properties": {"ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 1000}}}}}},
        "responses": {"200": {"description": "Batch point data"}},
    },
    "POST /search": {
        "summary": "Search for nearest neighbors",
        "tags": ["Search"],
        "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["query"], "properties": {"query": {"type": "array", "items": {"type": "number"}}, "k": {"type": "integer", "default": 10}, "distance": {"type": "string", "enum": ["euclidean", "cosine", "dot_product", "manhattan"]}, "filter": {"type": "object"}, "oversampling_factor": {"type": "number"}, "shard_key": {"type": "string"}}}}}},
        "responses": {"200": {"description": "Search results"}},
    },
    "POST /search/range": {
        "summary": "Range search",
        "tags": ["Search"],
        "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["query"], "properties": {"query": {"type": "array", "items": {"type": "number"}}, "radius": {"type": "number"}, "distance": {"type": "string"}}}}}},
        "responses": {"200": {"description": "Range search results"}},
    },
    "GET /api/cluster/info": {
        "summary": "Cluster information",
        "tags": ["Cluster"],
        "responses": {"200": {"description": "Cluster status and node info"}},
    },
    "GET /api/cluster/shards": {
        "summary": "List shards",
        "tags": ["Cluster"],
        "responses": {"200": {"description": "Shard list"}},
    },
    "GET /api/snapshots": {
        "summary": "List snapshots",
        "tags": ["Snapshots"],
        "responses": {"200": {"description": "Snapshot list"}},
    },
    "POST /api/snapshots": {
        "summary": "Create a snapshot",
        "tags": ["Snapshots"],
        "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"label": {"type": "string"}}}}}},
        "responses": {"201": {"description": "Snapshot created"}},
    },
    "POST /api/snapshots/{id}/restore": {
        "summary": "Restore a snapshot",
        "tags": ["Snapshots"],
        "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
        "responses": {"200": {"description": "Restore initiated"}},
    },
    "DELETE /api/snapshots/{id}": {
        "summary": "Delete a snapshot",
        "tags": ["Snapshots"],
        "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
        "responses": {"200": {"description": "Snapshot deleted"}},
    },
    "GET /api/schema": {
        "summary": "Get payload schema",
        "tags": ["Schema"],
        "responses": {"200": {"description": "Schema fields and raw JSON"}},
    },
    "GET /api/namespaces": {
        "summary": "List namespaces",
        "tags": ["Namespaces"],
        "responses": {"200": {"description": "Namespace list"}},
    },
    "POST /api/namespaces": {
        "summary": "Create a namespace",
        "tags": ["Namespaces"],
        "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}, "dimension": {"type": "integer"}, "index_type": {"type": "string"}}}}}},
        "responses": {"201": {"description": "Namespace created"}},
    },
    "GET /openapi.json": {
        "summary": "OpenAPI specification",
        "tags": ["System"],
        "responses": {"200": {"description": "OpenAPI 3.0 JSON spec"}},
    },
    "GET /docs": {
        "summary": "Swagger UI",
        "tags": ["System"],
        "responses": {"200": {"description": "Interactive API docs (HTML)"}},
    },
}


def _regex_to_openapi_path(pattern: re.Pattern[str]) -> str:
    """Convert a regex route pattern to an OpenAPI path template."""
    raw = pattern.pattern.lstrip("^").rstrip("$")
    raw = re.sub(r"\(\\d\+\)", "{id}", raw)
    raw = re.sub(r"\(\[\^/\]\+\)", "{name}", raw)
    return raw


def _build_openapi_spec() -> dict[str, Any]:
    """Generate an OpenAPI 3.0 spec from the registered routes."""
    paths: dict[str, dict[str, Any]] = {}

    method_routes = [
        ("get", _GET_ROUTES),
        ("post", _POST_ROUTES),
        ("delete", _DELETE_ROUTES),
    ]
    for method, routes in method_routes:
        for pattern, handler_name in routes:
            path = _regex_to_openapi_path(pattern)
            key = f"{method.upper()} {path}"
            meta = _ROUTE_METADATA.get(key, {})
            op: dict[str, Any] = {
                "operationId": handler_name.lstrip("_"),
                "summary": meta.get("summary", handler_name.replace("_handle_", "").replace("_", " ").title()),
                "tags": meta.get("tags", ["Other"]),
                "responses": meta.get("responses", {"200": {"description": "Success"}}),
            }
            if "parameters" in meta:
                op["parameters"] = meta["parameters"]
            if "requestBody" in meta:
                op["requestBody"] = meta["requestBody"]
            paths.setdefault(path, {})[method] = op

    return {
        "openapi": "3.0.3",
        "info": {
            "title": "GigaVector API",
            "version": "0.8.6",
            "description": "High-performance vector database with LLM integration",
        },
        "servers": [{"url": "/", "description": "Local server"}],
        "paths": paths,
    }


_SWAGGER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GigaVector API Docs</title>
<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css">
</head>
<body>
<div id="swagger-ui"></div>
<script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
<script>
SwaggerUIBundle({
  url: '/openapi.json',
  dom_id: '#swagger-ui',
  deepLinking: true,
  presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset],
  layout: "BaseLayout",
});
</script>
</body>
</html>
"""


class _DashboardHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server that carries a Database reference and lazy managers."""

    daemon_threads = True

    db: "Database"

    def __init__(self, db: "Database", server_address: tuple[str, int]) -> None:
        self.db = db
        self.start_time = time.time()
        self.total_requests = 0
        self.error_count = 0
        self.total_bytes_sent = 0
        self.total_bytes_received = 0
        self._sql_engine: Any = None
        self._graph_db: Any = None
        self._namespace_mgr: Any = None
        self._tiered_mgr: Any = None
        self._rbac_mgr: Any = None
        self._quota_mgr: Any = None
        self._collection_mgr: Any = None
        self._shard_mgr: Any = None
        self._cluster: Any = None
        self._snapshot_mgr: Any = None
        self._schema: Any = None
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._in_flight = 0
        self._in_flight_cv = threading.Condition()
        self._closing = False
        self.auth_token = ""
        self.allowed_origins: frozenset[str] = frozenset()
        self.data_dir = _default_data_dir()
        self.max_body_bytes = _DEFAULT_MAX_BODY_BYTES
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, _Handler)

    @contextmanager
    def in_flight(self) -> Iterator[None]:
        """Count a dispatched request so retire_db() can wait for it to finish."""
        with self._in_flight_cv:
            if self._closing:
                raise RuntimeError("dashboard server is shutting down")
            self._in_flight += 1
        try:
            yield
        finally:
            with self._in_flight_cv:
                self._in_flight -= 1
                self._in_flight_cv.notify_all()

    def wait_idle(self, timeout: float) -> bool:
        """Refuse new dispatches and wait until none is running; False on timeout."""
        with self._in_flight_cv:
            self._closing = True
            return self._in_flight_cv.wait_for(lambda: self._in_flight == 0, timeout)

    def swap_db(self, new_db: "Database") -> None:
        """Make new_db the active database and retire the old one with everything bound to it."""
        with self._lock:
            old_db, old_sql = self.db, self._sql_engine
            self.db, self._sql_engine = new_db, None
        if old_db is not None:
            self.retire_db(old_db, old_sql)

    def retire_db(self, old_db: "Database", *dependents: Any, timeout: float = 30.0) -> None:
        """Close old_db and its dependents once in-flight requests drain; leave them open on timeout."""
        with self._in_flight_cv:
            self._in_flight -= 1
            try:
                drained = self._in_flight_cv.wait_for(lambda: self._in_flight == 0, timeout)
            finally:
                self._in_flight += 1
        if drained:
            for handle in (*dependents, old_db):
                if handle is None:
                    continue
                try:
                    handle.close()
                except Exception:
                    pass

    def record_request(self) -> None:
        with self._stats_lock:
            self.total_requests += 1

    def record_traffic(self, *, sent_bytes: int = 0, received_bytes: int = 0) -> None:
        with self._stats_lock:
            self.total_bytes_sent += max(0, sent_bytes)
            self.total_bytes_received += max(0, received_bytes)

    def record_error(self) -> None:
        with self._stats_lock:
            self.error_count += 1

    def get_server_stats(self) -> tuple[int, int, int, int]:
        with self._stats_lock:
            return (
                self.total_requests,
                self.error_count,
                self.total_bytes_sent,
                self.total_bytes_received,
            )

    def get_sql_engine(self) -> Any:
        if self._sql_engine is None:
            with self._lock:
                if self._sql_engine is None:
                    from gigavector._core import SQLEngine
                    self._sql_engine = SQLEngine(self.db)
        return self._sql_engine

    def get_graph_db(self) -> Any:
        if self._graph_db is None:
            with self._lock:
                if self._graph_db is None:
                    from gigavector._core import GraphDB
                    self._graph_db = GraphDB()
        return self._graph_db

    def get_namespace_mgr(self) -> Any:
        if self._namespace_mgr is None:
            with self._lock:
                if self._namespace_mgr is None:
                    from gigavector._core import NamespaceManager
                    self._namespace_mgr = NamespaceManager()
        return self._namespace_mgr

    def get_tiered_mgr(self) -> Any:
        if self._tiered_mgr is None:
            with self._lock:
                if self._tiered_mgr is None:
                    from gigavector._core import TieredManager
                    self._tiered_mgr = TieredManager()
        return self._tiered_mgr

    def get_rbac_mgr(self) -> Any:
        if self._rbac_mgr is None:
            with self._lock:
                if self._rbac_mgr is None:
                    from gigavector._core import RBACManager
                    self._rbac_mgr = RBACManager()
        return self._rbac_mgr

    def get_quota_mgr(self) -> Any:
        if self._quota_mgr is None:
            with self._lock:
                if self._quota_mgr is None:
                    from gigavector._core import QuotaManager
                    self._quota_mgr = QuotaManager()
        return self._quota_mgr

    def get_collection_mgr(self) -> Any:
        if self._collection_mgr is None:
            with self._lock:
                if self._collection_mgr is None:
                    from gigavector._core import CollectionManager
                    self._collection_mgr = CollectionManager()
        return self._collection_mgr

    def get_shard_mgr(self) -> Any:
        if self._shard_mgr is None:
            with self._lock:
                if self._shard_mgr is None:
                    from gigavector._core import ShardManager
                    self._shard_mgr = ShardManager()
        return self._shard_mgr

    def get_cluster(self) -> Any:
        if self._cluster is None:
            with self._lock:
                if self._cluster is None:
                    from gigavector._core import Cluster, ClusterConfig
                    listen = os.environ.get("GV_DASHBOARD_CLUSTER_LISTEN") or "127.0.0.1:7000"
                    secret = os.environ.get("GV_CLUSTER_SECRET") or None
                    host = listen.rsplit(":", 1)[0].strip("[]")
                    cfg = ClusterConfig(listen_address=listen, secret=secret,
                                        allow_unauthenticated=secret is None and _is_loopback(host))
                    self._cluster = Cluster(cfg)
        return self._cluster

    def get_snapshot_mgr(self) -> Any:
        if self._snapshot_mgr is None:
            with self._lock:
                if self._snapshot_mgr is None:
                    from gigavector._core import SnapshotManager
                    self._snapshot_mgr = SnapshotManager()
        return self._snapshot_mgr

    def get_schema(self) -> Any:
        if self._schema is None:
            with self._lock:
                if self._schema is None:
                    from gigavector._core import Schema
                    self._schema = Schema()
        return self._schema

    def close_managers(self) -> None:
        for mgr in (self._sql_engine, self._graph_db, self._namespace_mgr,
                     self._tiered_mgr, self._rbac_mgr, self._quota_mgr,
                     self._collection_mgr, self._shard_mgr, self._cluster,
                     self._snapshot_mgr, self._schema):
            if mgr is not None and hasattr(mgr, "close"):
                try:
                    mgr.close()
                except Exception:
                    pass


class DashboardServer:
    """Pure-Python dashboard server for GigaVector.

    Uses :mod:`http.server` from the stdlib - no C HTTP library required.

    Example::

        from gigavector import Database, IndexType
        from gigavector.dashboard.server import DashboardServer

        db = Database.open(None, dimension=4, index=IndexType.FLAT)
        server = DashboardServer(db, port=6969)
        server.start()
        # Prints http://127.0.0.1:6969/dashboard#token=... to stderr
        server.wait()
        server.stop()

    Security defaults: binds 127.0.0.1 (pass ``host`` or set ``GV_DASHBOARD_HOST`` to
    expose it), every API route needs ``Authorization: Bearer <token>`` (``auth_token``,
    else ``GV_DASHBOARD_TOKEN``, else a random token printed at start; ``""`` disables
    auth and is only accepted on a loopback bind), no CORS unless ``allowed_origins`` /
    ``GV_DASHBOARD_CORS_ORIGINS`` lists origins, save/backup/restore paths are confined to
    ``data_dir`` (``GV_DASHBOARD_DATA_DIR``, default ``~/.gigavector/dashboard``) and
    request bodies are capped at ``max_body_bytes``.
    """

    def __init__(self, db: "Database", *, host: str | None = None, port: int = 6969,
                 auth_token: str | None = None, data_dir: str | None = None,
                 allowed_origins: list[str] | tuple[str, ...] | None = None,
                 max_body_bytes: int = _DEFAULT_MAX_BODY_BYTES) -> None:
        self._db = db
        self._host = host or os.environ.get("GV_DASHBOARD_HOST") or "127.0.0.1"
        self._port = port
        self._token_generated = False
        if auth_token is None:
            auth_token = os.environ.get("GV_DASHBOARD_TOKEN")
        if auth_token is None:
            auth_token = secrets.token_urlsafe(32)
            self._token_generated = True
        if not auth_token and not _is_loopback(self._host):
            raise ValueError("refusing to disable dashboard auth on a non-loopback bind")
        self._auth_token = auth_token
        self._data_dir = os.path.abspath(data_dir or _default_data_dir())
        if allowed_origins is None:
            env = os.environ.get("GV_DASHBOARD_CORS_ORIGINS", "")
            allowed_origins = [o.strip() for o in env.split(",") if o.strip()]
        self._allowed_origins = frozenset(o for o in allowed_origins if o and o != "*")
        self._max_body_bytes = max(1, int(max_body_bytes))
        self._httpd: _DashboardHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the dashboard server in a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Server is already running")

        if self._httpd is not None:
            self._httpd.server_close()
            self._httpd = None

        self._thread = None

        self._httpd = _DashboardHTTPServer(self._db, (self._host, self._port))
        self._httpd.auth_token = self._auth_token
        self._httpd.allowed_origins = self._allowed_origins
        self._httpd.data_dir = self._data_dir
        self._httpd.max_body_bytes = self._max_body_bytes
        try:
            os.makedirs(self._data_dir, mode=0o700, exist_ok=True)
        except OSError:
            pass
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        if self._token_generated:
            print(f"[gigavector] dashboard: {self.login_url}", file=sys.stderr, flush=True)

    def stop(self) -> None:
        """Stop the dashboard server."""
        httpd, self._httpd = self._httpd, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        if httpd is not None:
            if httpd.wait_idle(timeout=30.0):
                httpd.close_managers()

    def wait(self) -> None:
        """Block until the dashboard server thread stops."""
        if self._thread is None:
            raise RuntimeError("Server is not running")

        try:
            self._thread.join()
        except KeyboardInterrupt:
            self.stop()
            raise

    def is_running(self) -> bool:
        """Return whether the dashboard server thread is currently alive."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        return f"http://localhost:{self._port}/dashboard"

    @property
    def token(self) -> str:
        """Bearer token API clients must send ("" when auth is disabled)."""
        return self._auth_token

    @property
    def data_dir(self) -> str:
        return self._data_dir

    @property
    def login_url(self) -> str:
        """Dashboard URL carrying the token in the fragment (never sent to the server)."""
        port = self._port
        address = getattr(self._httpd, "server_address", None)
        if isinstance(address, tuple) and len(address) >= 2:
            port = address[1]
        host = self._host if ":" not in self._host else f"[{self._host}]"
        frag = f"#token={self._auth_token}" if self._auth_token else ""
        return f"http://{host}:{port}/dashboard{frag}"
