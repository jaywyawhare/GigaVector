#!/usr/bin/env python3
"""Write clients/openapi.json, the description of the REST API: gen_openapi.py [--check]"""
import copy, json, pathlib, sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "clients" / "openapi.json"


def ref(name):
    return {"$ref": f"#/components/schemas/{name}"}


def obj(props, required=(), **more):
    out = {"type": "object", "properties": props, **more}
    if required:
        out["required"] = list(required)
    return out


def arr(items, **more):
    return {"type": "array", "items": items, **more}


def whole(lo=0, hi=None, **more):
    return {"type": "integer", "minimum": lo, **({"maximum": hi} if hi else {}), **more}


STR, NUM, BOOL = {"type": "string"}, {"type": "number"}, {"type": "boolean"}
VECTOR, VECTOR_IN, ID, META, FILTER = ref("Vector"), ref("VectorInput"), ref("Id"), ref("Metadata"), ref("Filter")
KNN = {
    "k": whole(1, 65536, default=10),
    "distance": ref("Distance"),
    "filter": FILTER,
    "ef_search": whole(1, 65536, description="HNSW candidates for this query"),
    "nprobe": whole(1, 65536, description="Inverted lists probed for this query"),
    "include_vectors": {**BOOL, "default": False},
    "include_metadata": BOOL,
}
MATCH = {
    "prefix": {"type": "string", "enum": ["off", "last", "star"], "default": "off",
               "description": "last: the last word may be unfinished; star: words ending in * are prefixes"},
    "fuzzy": {"enum": [0, 1, 2, "auto"], "default": 0, "description": "Typing errors allowed per word"},
    "highlight": {"oneOf": [BOOL, obj({"pre_tag": {**STR, "default": "<em>"}, "post_tag": {**STR, "default": "</em>"},
                                       "max_length": whole(1, 65536, default=160),
                                       "escape_html": {**BOOL, "default": False}})]},
}
LIST = {"limit": whole(1, 1000, default=100), "cursor": STR, "filter": FILTER, "include_vectors": BOOL,
        "include_metadata": BOOL}

SCHEMAS = {
    "Id": {"type": "string", "minLength": 1, "maxLength": 255,
           "description": "A row's stable id: 1 to 255 bytes without control characters. It survives compaction; "
                          "the number of a row does not."},
    "Vector": arr(NUM, description="As many finite numbers as the database has dimensions"),
    "VectorInput": {"oneOf": [ref("Vector"), {**STR, "contentEncoding": "base64",
                                              "description": "The same values as little-endian float32 in padded base64"}]},
    "Metadata": {"type": "object", "additionalProperties": {"type": ["string", "number", "boolean"]},
                 "description": "Stored as strings; the key chunk_id is reserved"},
    "Filter": {"oneOf": [{**STR, "description": "An expression, for example: color == \"red\" AND price < 10"},
                         {"type": "object", "additionalProperties": {"type": ["string", "number", "boolean"]},
                          "description": "Every field must equal its value"}]},
    "Distance": {"type": "string", "enum": ["euclidean", "cosine", "dot_product", "manhattan", "hamming", "jaccard"],
                 "default": "euclidean"},
    "Error": obj({"error": STR, "message": STR}, ["error"]),
    "Item": obj({"id": ID, "data": VECTOR_IN, "metadata": META}, ["data"]),
    "Write": {"oneOf": [ref("Item"), obj({"vectors": arr(ref("Item"))}, ["vectors"])]},
    "Written": obj({"success": BOOL, "inserted": whole(), "upserted": whole(), "created": whole(), "failed": whole(),
                    "indices": arr({"type": ["integer", "null"]}),
                    "errors": arr(obj({"item": whole(), "id": ID, "error": STR}))},
                   ["success", "failed", "indices", "errors"]),
    "Update": obj({"data": VECTOR_IN, "metadata": META}, minProperties=1,
                  description="Fields left out keep their value; metadata keys are merged"),
    "Row": obj({"index": whole(description="Row number; changes at compaction"), "id": ID, "data": VECTOR,
                "metadata": META}, ["index"]),
    "Hit": obj({"index": whole(), "id": ID, "distance": NUM, "data": VECTOR, "metadata": META},
               ["index", "distance"]),
    "ScoredHit": obj({"index": whole(), "id": ID, "score": NUM, "distance": NUM, "text_score": NUM, "highlight": STR,
                      "data": VECTOR, "metadata": META}, ["index", "score"]),
    "Hits": obj({"results": arr(ref("Hit")), "count": whole(), "latency_ms": NUM}, ["results", "count"]),
    "ScoredHits": obj({"results": arr(ref("ScoredHit")), "count": whole(), "latency_ms": NUM},
                      ["results", "count"]),
    "Search": obj({"query": VECTOR_IN, **KNN, "autocut": {**NUM, "description": "Stop at this many jumps in distance"}},
                  ["query"]),
    "RangeSearch": obj({"query": VECTOR_IN, "radius": {**NUM, "minimum": 0, "default": 1},
                        "max_results": whole(1, 65536, default=100), **{k: KNN[k] for k in KNN if k != "k"}},
                       ["query"]),
    "BatchSearch": obj({"queries": arr(VECTOR_IN, minItems=1, maxItems=10000), **KNN}, ["queries"],
                       description="queries times k may not exceed 65536"),
    "BatchHits": obj({"results": arr(arr(ref("Hit"))), "query_count": whole(), "latency_ms": NUM},
                     ["results", "query_count"]),
    "TextSearch": obj({"query": STR, "k": KNN["k"], "filter": FILTER, **MATCH,
                       "phrase": {**BOOL, "default": False, "description": "Only rows with the words in this order"}, "include_vectors": BOOL,
                       "include_metadata": BOOL}, ["query"]),
    "HybridSearch": obj({"query": VECTOR_IN, "text": STR, **KNN, **MATCH,
                         "fusion": {"type": "string", "enum": ["rrf", "linear", "dbsf"], "default": "rrf"},
                         "vector_weight": {**NUM, "minimum": 0}, "text_weight": {**NUM, "minimum": 0},
                         "rrf_k": {**NUM, "exclusiveMinimum": 0}, "candidates": whole(1, 65536)},
                        ["query", "text"]),
    "List": obj(LIST),
    "Page": obj({"vectors": arr(ref("Row")), "count": whole(),
                 "next_cursor": {"type": ["string", "null"], "description": "null after the last row"}},
                ["vectors", "count", "next_cursor"]),
    "Fetch": obj({"ids": arr(ID, minItems=1, maxItems=10000), "include_vectors": BOOL, "include_metadata": BOOL},
                 ["ids"]),
    "Fetched": obj({"vectors": arr(ref("Row")), "missing": arr(ID)}, ["vectors", "missing"]),
    "Remove": {"oneOf": [obj({"ids": arr(ID, minItems=1, maxItems=10000)}, ["ids"]),
                         obj({"filter": FILTER}, ["filter"])]},
    "Removed": obj({"deleted": whole(), "missing": arr(ID)}, ["deleted", "missing"]),
    "Sql": obj({"query": {**STR, "description": "One statement; UPDATE, INSERT and DELETE need those permissions"}},
               ["query"]),
    "SqlResult": {"oneOf": [obj({"columns": arr(STR), "row_count": whole(), "rows": arr(obj(
        {"index": whole(), "id": ID, "distance": NUM, "values": arr({"type": ["string", "null"]}),
         "metadata": META}))}, ["columns", "rows", "row_count"]), obj({"affected": whole()}, ["affected"])]},
    "Train": obj({"vectors": arr(VECTOR_IN, minItems=1)}, ["vectors"]),
    "Job": obj({"job_id": whole(), "kind": STR, "status": {"type": "string",
                "enum": ["queued", "running", "succeeded", "failed"]}, "status_url": STR, "message": STR},
               ["job_id", "kind", "status"]),
    "CollectionSpec": obj({"dimension": whole(1, 65536), "index": {"type": "string", "default": "hnsw", "enum": [
        "kdtree", "hnsw", "ivfpq", "flat", "ivfflat", "pq", "lsh", "ivfsq8", "diskann", "ivfturboquant", "ivfdisk",
        "rabitq"]}, "metric": ref("Distance"), "text_field": {"type": ["string", "null"], "description": "Metadata key searched by text"},
        "max_vectors": whole(), "max_memory_bytes": whole()}, ["dimension"]),
    "Collection": {"allOf": [ref("CollectionSpec"), obj({"name": STR, "created_at": whole(),
                                                         "vector_count": whole(), "memory_bytes": whole()},
                                                        ["name"])]},
    "Collections": obj({"count": whole(), "collections": arr(ref("Collection"))}, ["count", "collections"]),
    "Transaction": obj({"txn_id": STR}, ["txn_id"]),
    "TransactionWrite": {"oneOf": [obj({"txn_id": STR, "data": VECTOR_IN}, ["txn_id", "data"]),
                                   obj({"txn_id": STR, "vectors": arr(VECTOR_IN)}, ["txn_id", "vectors"])]},
    "Object": {"type": "object"},
}

R, W, D, A = "read", "write", "delete", "admin"
OPEN, IN_COLLECTION = None, True
OPS = [
    ("get", "/health", OPEN, "health", "Whether the server can answer", None, {200: "Object", 503: "Object"}),
    ("get", "/livez", OPEN, "livez", "Whether the process runs", None, {200: "Object"}),
    ("get", "/readyz", OPEN, "readyz", "Whether requests can be served", None, {200: "Object", 503: "Object"}),
    ("get", "/health/details", R, "healthDetails", "Health with counters", None, {200: "Object", 503: "Object"}, True),
    ("get", "/stats", R, "stats", "Row counts and request counters", None, {200: "Object"}, True),
    ("get", "/metrics", R, "metrics", "Prometheus metrics", None, {200: "text"}, True),
    ("get", "/vectors", R, "listVectors", "List rows page by page", "?List", {200: "Page"}, True),
    ("post", "/vectors", W, "insertVectors", "Insert one row or many", "Write", {201: "Written", 200: "Written", 409: "Error"}, True),
    ("post", "/vectors/upsert", W, "upsertVectors", "Insert rows or replace those with the same ids", "Write",
     {201: "Written", 200: "Written"}, True),
    ("post", "/vectors/list", R, "listVectorsPost", "List rows page by page", "List?", {200: "Page"}, True),
    ("post", "/vectors/get", R, "fetchVectors", "Read rows by id", "Fetch", {200: "Fetched"}, True),
    ("post", "/vectors/delete", D, "deleteVectors", "Delete rows by id or by filter", "Remove", {200: "Removed"}, True),
    ("get", "/vectors/id/{id}", R, "getById", "Read a row by id", None, {200: "Row", 404: "Error"}, True),
    ("put", "/vectors/id/{id}", W, "updateById", "Change a row's vector or metadata", "Update",
     {200: "Object", 404: "Error"}, True),
    ("delete", "/vectors/id/{id}", D, "deleteById", "Delete a row by id", None, {200: "Object", 404: "Error"}, True),
    ("get", "/vectors/{index}", R, "getByIndex", "Read a row by number", None, {200: "Row", 404: "Error"}, True),
    ("put", "/vectors/{index}", W, "updateByIndex", "Change a row by number", "Update",
     {200: "Object", 404: "Error"}, True),
    ("delete", "/vectors/{index}", D, "deleteByIndex", "Delete a row by number", None,
     {200: "Object", 404: "Error"}, True),
    ("post", "/search", R, "search", "The k nearest rows", "Search", {200: "Hits"}, True),
    ("post", "/search/range", R, "searchRange", "Rows within a distance", "RangeSearch", {200: "Hits"}, True),
    ("post", "/search/batch", R, "searchBatch", "Many searches at once", "BatchSearch", {200: "BatchHits"}, True),
    ("post", "/search/text", R, "searchText", "BM25 search over the text field", "TextSearch",
     {200: "ScoredHits"}, True),
    ("post", "/search/hybrid", R, "searchHybrid", "Vector and text search fused", "HybridSearch",
     {200: "ScoredHits"}, True),
    ("post", "/sql", R, "sql", "Run one SQL statement", "Sql", {200: "SqlResult"}, True),
    ("post", "/txn/begin", W, "txnBegin", "Start a transaction", None, {200: "Transaction"}, True),
    ("post", "/txn/commit", W, "txnCommit", "Apply a transaction", "Transaction", {200: "Object", 409: "Error"}, True),
    ("post", "/txn/rollback", W, "txnRollback", "Drop a transaction", "Transaction", {200: "Object"}, True),
    ("post", "/txn/vectors", W, "txnVectors", "Stage inserts", "TransactionWrite", {200: "Object"}, True),
    ("post", "/txn/delete", D, "txnDelete", "Stage a delete by number",
     obj({"txn_id": STR, "index": whole()}, ["txn_id", "index"]), {200: "Object"}, True),
    ("post", "/txn/search", R, "txnSearch", "Search including staged rows",
     obj({"txn_id": STR, "query": VECTOR_IN, "k": KNN["k"], "distance": ref("Distance")}, ["txn_id", "query"]),
     {200: "Object"}, True),
    ("post", "/train", A, "train", "Train the index", "Train", {202: "Job"}, True),
    ("post", "/ivfdisk/train", A, "trainIvfdisk", "Train an ivfdisk index", "Train", {202: "Job"}, True),
    ("post", "/compact", A, "compact", "Reclaim deleted rows", None, {202: "Job"}, True),
    ("post", "/backup", A, "backup", "Write a backup into the server's backup directory",
     (obj({"name": {**STR, "pattern": "^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?$", "maxLength": 128}}), False),
     {202: "Job", 409: "Error"}, True),
    ("post", "/save", A, "save", "Write a snapshot below the data directory", obj({"filepath": STR}, ["filepath"]),
     {202: "Job"}),
    ("get", "/jobs/{job}", A, "job", "State of a queued job", None, {200: "Job", 404: "Error"}, True),
    ("get", "/collections", R, "listCollections", "The collections this key may read", None, {200: "Collections"}),
    ("get", "/collections/{name}", R, "getCollection", "Describe a collection", None,
     {200: "Collection", 404: "Error"}),
    ("put", "/collections/{name}", A, "createCollection", "Create a collection", "CollectionSpec",
     {201: "Collection", 409: "Error"}),
    ("delete", "/collections/{name}", A, "dropCollection", "Delete a collection and its rows", None,
     {200: "Object", 404: "Error"}),
    ("get", "/graph/stats", R, "graphStats", "Size of the graph", None, {200: "Object"}),
    ("get", "/kg/expand", R, "kgExpand", "Triples around seed entities", "?seed", {200: "Object"}),
    ("post", "/graph/wal/attach", A, "graphWalAttach", "Log graph writes to a file", "Object", {200: "Object"}),
    ("post", "/graph/wal/checkpoint", A, "graphWalCheckpoint", "Snapshot the graph", "Object", {200: "Object"}),
    ("post", "/kg/wal/attach", A, "kgWalAttach", "Log knowledge graph writes to a file", "Object", {200: "Object"}),
    ("post", "/kg/wal/checkpoint", A, "kgWalCheckpoint", "Snapshot the knowledge graph", "Object", {200: "Object"}),
]

NAME = {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,63}$"}
PATH_PARAMS = {"{id}": ID, "{index}": whole(), "{job}": whole(), "{name}": NAME}
QUERY = {"?List": [{"name": k, "in": "query", "schema": STR if k == "filter" else v} for k, v in LIST.items()],
         "?seed": [{"name": "seed", "in": "query", "required": True, "schema": arr(whole())},
                   {"name": "radius", "in": "query", "schema": whole()}]}


def answer(code, schema):
    if schema == "text":
        return {"description": "OK", "content": {"text/plain": {"schema": STR}}}
    return {"description": {200: "OK", 201: "Created", 202: "Queued", 404: "Not found", 409: "Conflict",
                            503: "Unavailable"}[code],
            "content": {"application/json": {"schema": ref(schema)}}}


def operation(method, path, perm, name, summary, body, answers, *_):
    op = {"operationId": name, "summary": summary, "x-permission": perm or "none",
          "responses": {str(c): answer(c, s) for c, s in sorted(answers.items())}}
    if perm:
        op["responses"]["default"] = {"$ref": "#/components/responses/Error"}
    else:
        op["security"] = []
    params = [{"name": p[1:-1], "in": "path", "required": True, "schema": s} for p, s in PATH_PARAMS.items()
              if p in path]
    if isinstance(body, str) and body.startswith("?"):
        params += QUERY[body]
    elif body:
        schema, needed = body if isinstance(body, tuple) else (body, True)
        if isinstance(schema, str):
            needed = not schema.endswith("?")
            schema = ref(schema.rstrip("?"))
        op["requestBody"] = {"required": needed, "content": {"application/json": {"schema": schema}}}
    if params:
        op["parameters"] = params
    return op


def spec():
    paths = {}
    for o in OPS:
        paths.setdefault(o[1], {})[o[0]] = operation(*o)
    for o in OPS:
        if len(o) < 8:
            continue
        op = copy.deepcopy(paths[o[1]][o[0]])
        op["operationId"] += "InCollection"
        op["summary"] += ", in a collection"
        op.setdefault("parameters", []).insert(0, {"name": "collection", "in": "path", "required": True,
                                                   "schema": NAME})
        op["responses"].setdefault("404", answer(404, "Error"))
        paths.setdefault("/collections/{collection}" + o[1], {})[o[0]] = op
    return {
        "openapi": "3.1.0",
        "info": {"title": "GigaVector", "version": "1",
                 "description": "Vector, text and graph search over HTTP. A path below /collections/{collection} "
                                "works on that collection, the same path without it on the main database."},
        "servers": [{"url": "http://localhost:8080"}],
        "security": [{"ApiKey": []}, {"Bearer": []}],
        "paths": paths,
        "components": {
            "securitySchemes": {"ApiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"},
                                "Bearer": {"type": "http", "scheme": "bearer"}},
            "responses": {"Error": {
                "description": "400 bad request, 401 no valid key, 403 not permitted, 404 not found, 413 body too "
                               "large, 429 over the rate limit or quota, 503 busy",
                "content": {"application/json": {"schema": ref("Error")}}}},
            "schemas": SCHEMAS},
    }


def main():
    text = json.dumps(spec(), indent=1) + "\n"
    if "--check" not in sys.argv[1:]:
        OUT.write_text(text)
    elif OUT.read_text() != text:
        sys.exit("clients/openapi.json is stale; run scripts/gen_openapi.py")


main()
