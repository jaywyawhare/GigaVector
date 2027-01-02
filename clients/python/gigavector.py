"""Python client for the GigaVector HTTP (REST) API.

Standalone (stdlib only) - talks to a remote gvserver over HTTP. This is
distinct from the in-process cffi bindings under ``python/src/gigavector``.

    from gigavector import GigaVector, Distance

    c = GigaVector("http://localhost:8080", api_key="secret")
    c.upsert([{"id": "doc-1", "data": [1, 0, 0, 0], "metadata": {"tag": "a"}}])
    for hit in c.search([1, 0, 0, 0], k=5, distance=Distance.COSINE, filter='tag == "a"'):
        print(hit["id"], hit["distance"])

    c.create_collection("docs", 4)
    docs = c.collection("docs")          # the same methods, inside one collection

``GigaVector(url, packed=True)`` sends vectors as base64 float32 text instead of number arrays, which is several
times faster for large ones. Servers up to 0.8.25 refuse it with a 400.
"""

from __future__ import annotations

import array
import base64
import http.client
import json
import os
import select
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator


class Distance:
    EUCLIDEAN = "euclidean"
    COSINE = "cosine"
    DOT_PRODUCT = "dot_product"
    MANHATTAN = "manhattan"
    HAMMING = "hamming"
    JACCARD = "jaccard"


class GigaVectorError(Exception):
    """Raised for non-2xx responses."""

    def __init__(self, status: int, code: str | None, message: str | None):
        super().__init__(f"gigavector {status} {code or ''}: {message or ''}".strip())
        self.status = status
        self.code = code


_MAX_IDLE = 32


class _Pool:
    """Idle keep-alive connections to one server, shared by a client and its collections."""

    def __init__(self, base_url: str):
        self.pid, self.idle = os.getpid(), []
        url = urllib.parse.urlsplit(base_url)
        self.kind = {"http": http.client.HTTPConnection, "https": http.client.HTTPSConnection}.get(url.scheme)
        if url.scheme in urllib.request.getproxies() and not urllib.request.proxy_bypass(url.netloc):
            self.kind = None
        self.netloc, self.path = url.netloc, url.path

    def take(self) -> Any:
        """An idle connection the server has not closed, or None."""
        if self.pid != os.getpid():
            self.pid, self.idle = os.getpid(), []
        while True:
            try:
                conn = self.idle.pop()
            except IndexError:
                return None
            if not _readable(conn.sock):
                return conn
            conn.close()

    def close(self) -> None:
        conn = self.take()
        while conn is not None:
            conn.close()
            conn = self.take()

    def __del__(self) -> None:
        self.close()

    def exchange(self, method: str, path: str, data: bytes | None, headers: dict, timeout: float) -> tuple[int, bytes]:
        """Send one request and read its whole answer, over an idle connection when there is one."""
        conn = self.take()
        if conn is not None:
            try:
                return self._send(conn, method, path, data, headers, timeout)
            except _Stale:
                pass
        try:
            return self._send(self.kind(self.netloc), method, path, data, headers, timeout)
        except _Stale as e:
            raise e.__cause__ from None

    def _send(self, conn: Any, method: str, path: str, data: bytes | None, headers: dict,
              timeout: float) -> tuple[int, bytes]:
        """One attempt; raises _Stale when the connection broke and the request is safe to repeat."""
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
        try:
            try:
                conn.request(method, self.path + path, data, headers)
            except ConnectionError as e:
                raise _Stale from urllib.error.URLError(e)
            except OSError as e:
                raise urllib.error.URLError(e) from None
            try:
                resp = conn.getresponse()
            except ConnectionError as e:
                if method != "GET":
                    raise
                raise _Stale from e
            raw = resp.read()
        except BaseException:
            conn.close()
            raise
        if conn.sock is not None and len(self.idle) < _MAX_IDLE:
            self.idle.append(conn)
        else:
            conn.close()
        return resp.status, raw


class _Stale(Exception):
    """The server closed the connection before it took the request."""


def _readable(sock: Any) -> bool:
    """Whether an idle socket has data or was closed; either way it cannot carry another request."""
    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(sock, select.POLLIN)
        return bool(poller.poll(0))
    return bool(select.select([sock], [], [], 0)[0])


def _quote(part: str) -> str:
    return urllib.parse.quote(part, safe="")


def _collection_path(name: str) -> str:
    return "/collections/" + _quote(name)


def _pack(vector: Any) -> str:
    """Base64 of the little-endian float32 values of a numpy array or any iterable of numbers."""
    if getattr(vector, "ndim", 1) != 1:
        raise ValueError("a vector must have one dimension")
    if hasattr(vector, "astype") and hasattr(vector, "tobytes"):
        return base64.b64encode(vector.astype("<f4").tobytes()).decode()
    values = array.array("f", list(vector))
    if sys.byteorder == "big":
        values.byteswap()
    return base64.b64encode(values.tobytes()).decode()


def _given(**fields: Any) -> dict:
    return {k: v for k, v in fields.items() if v is not None}


class GigaVector:
    """A server's main database, or one collection of it: see :meth:`collection`."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 30.0,
                 collection: str | None = None, packed: bool = False):
        self.base_url = base_url.rstrip("/")
        self._scope = _collection_path(collection) if collection is not None else ""
        self.api_key = api_key
        self.timeout = timeout
        self.packed = packed
        self._vector = _pack if packed else list
        self._pool = _Pool(self.base_url)

    def _request(self, method: str, path: str, body: Any = None) -> Any:
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        status, raw = 0, b""
        if self._pool.kind:
            status, raw = self._pool.exchange(method, path, data, headers, self.timeout)
        if status < 400 and not 200 <= status < 300:
            status, raw = self._open(method, path, data, headers)
        if 200 <= status < 300:
            return json.loads(raw) if raw else None
        try:
            obj = json.loads(raw)
        except Exception:
            obj = {}
        raise GigaVectorError(status, obj.get("error"), obj.get("message"))

    def _open(self, method: str, path: str, data: bytes | None, headers: dict) -> tuple[int, bytes]:
        """The same request through urllib, which knows proxies and redirects."""
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def close(self) -> None:
        """Close the idle connections; the next request opens a new one."""
        self._pool.close()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def collection(self, name: str) -> "GigaVector":
        """The same client working inside collection ``name``."""
        scoped = GigaVector(self.base_url, self.api_key, self.timeout, name, self.packed)
        scoped._pool = self._pool
        return scoped

    def create_collection(self, name: str, dimension: int, **options: Any) -> dict:
        """Create a collection; options: index, metric, text_field, max_vectors, max_memory_bytes."""
        return self._request("PUT", _collection_path(name), {"dimension": dimension, **options})

    def list_collections(self) -> list:
        return self._request("GET", "/collections")["collections"]

    def describe_collection(self, name: str) -> dict:
        return self._request("GET", _collection_path(name))

    def drop_collection(self, name: str) -> dict:
        return self._request("DELETE", _collection_path(name))

    def _data(self, method: str, path: str, body: Any = None) -> Any:
        return self._request(method, self._scope + path, body)

    def _items(self, items) -> list:
        if not self.packed:
            return list(items)
        return [{**item, "data": _pack(item["data"])} for item in items]

    def add_vector(self, data, metadata: dict | None = None, id: str | None = None) -> dict:
        body: dict[str, Any] = {"data": self._vector(data)}
        if metadata:
            body["metadata"] = metadata
        if id is not None:
            body["id"] = id
        return self._data("POST", "/vectors", body)

    def add(self, items) -> dict:
        """Insert ``[{"id"?, "data", "metadata"?}, ...]``; an id that exists fails that item."""
        return self._data("POST", "/vectors", {"vectors": self._items(items)})

    def upsert(self, items) -> dict:
        """Insert items, replacing the rows that already have their ids."""
        return self._data("POST", "/vectors/upsert", {"vectors": self._items(items)})

    def get(self, id: str) -> dict:
        return self._data("GET", "/vectors/id/" + _quote(id))

    def fetch(self, ids, include_vectors: bool = True) -> dict:
        """Read many ids at once: ``{"vectors": [...], "missing": [...]}``."""
        return self._data("POST", "/vectors/get", {"ids": list(ids), "include_vectors": include_vectors})

    def update(self, id: str, data=None, metadata: dict | None = None) -> dict:
        body: dict[str, Any] = {}
        if data is not None:
            body["data"] = self._vector(data)
        if metadata is not None:
            body["metadata"] = metadata
        return self._data("PUT", "/vectors/id/" + _quote(id), body)

    def delete(self, ids=None, filter: str | dict | None = None) -> dict:
        """Delete the rows with these ids, or those matching ``filter``."""
        return self._data("POST", "/vectors/delete",
                          _given(ids=list(ids) if ids is not None else None, filter=filter))

    def list(self, limit: int = 100, cursor: str | None = None, **options: Any) -> dict:
        """One page of rows; pass its ``next_cursor`` to get the next one."""
        return self._data("POST", "/vectors/list", _given(limit=limit, cursor=cursor, **options))

    def scroll(self, limit: int = 100, **options: Any) -> Iterator[dict]:
        """Every row, page by page."""
        cursor = None
        while True:
            page = self.list(limit, cursor, **options)
            yield from page["vectors"]
            cursor = page["next_cursor"]
            if not cursor:
                return

    def search(self, query, k: int, distance: str | None = None, **options: Any) -> list:
        """Nearest rows by ``distance``, or the collection's metric; options: filter, ef_search, nprobe, include_vectors, include_metadata, autocut."""
        res = self._data("POST", "/search", _given(query=self._vector(query), k=k, distance=distance, **options))
        return (res or {}).get("results", [])

    def search_batch(self, queries, k: int, distance: str | None = None, **options: Any) -> list:
        """One list of hits per query."""
        return self._data("POST", "/search/batch", _given(queries=[self._vector(q) for q in queries], k=k,
                                                          distance=distance, **options))["results"]

    def search_text(self, query: str, k: int = 10, **options: Any) -> list:
        """BM25 search over the text field of the database; options: filter, prefix, fuzzy, phrase, highlight."""
        return self._data("POST", "/search/text", _given(query=query, k=k, **options))["results"]

    def search_hybrid(self, query, text: str, k: int = 10, **options: Any) -> list:
        """Both searches fused; options: fusion, *_weight, rrf_k, candidates, and those of search_text but phrase."""
        return self._data("POST", "/search/hybrid", _given(query=self._vector(query), text=text, k=k, **options))["results"]

    def sql(self, query: str) -> dict:
        return self._data("POST", "/sql", {"query": query})

    def stats(self) -> dict:
        return self._data("GET", "/stats")
