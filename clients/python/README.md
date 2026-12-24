# GigaVector Python client (REST)

Standalone stdlib-only client for talking to a remote `gvserver` over HTTP.
(Distinct from the in-process cffi bindings under `python/src/gigavector`.)

```python
from gigavector import GigaVector, Distance

c = GigaVector("http://localhost:6969", api_key="secret")
c.upsert([{"id": "doc-1", "data": [1, 0, 0, 0], "metadata": {"tag": "a"}}])
for hit in c.search([1, 0, 0, 0], k=5, distance=Distance.COSINE, filter='tag == "a"'):
    print(hit["id"], hit["distance"])

c.create_collection("docs", 4, text_field="body")
docs = c.collection("docs")  # the same methods, inside one collection
docs.search_hybrid([1, 0, 0, 0], "red fox", k=5)
for row in docs.scroll():
    print(row["id"])
```

Requests reuse idle connections, one per thread that is asking; `close()` drops them.

`GigaVector(url, packed=True)` sends vectors as base64 float32 text instead of number
arrays: smaller, several times faster to insert, and it takes numpy arrays as they are.
Servers up to 0.8.25 refuse it with a 400.

Keep `id`, not `index`: the server renumbers rows when it reclaims deleted
ones. [`clients/openapi.json`](../openapi.json) describes every route.

Run tests: `python3 -m unittest`. `test_client.py` needs a server (`GV_URL`,
`GV_API_KEY`) and is skipped without one; `make clients-test` starts it.

## LangChain

`gigavector_langchain.GigaVectorStore` is a LangChain `VectorStore` backed by a
remote GigaVector server (embeddings are computed client-side by any LangChain
`Embeddings`; the document text is kept in metadata so `similarity_search` can
rebuild `Document`s):

```python
from langchain_openai import OpenAIEmbeddings
from gigavector_langchain import GigaVectorStore

store = GigaVectorStore.from_texts(
    ["hello", "world"], OpenAIEmbeddings(),
    ids=["greeting", "planet"],
    base_url="http://localhost:6969", api_key="secret", collection="docs",
)
docs = store.similarity_search("hello", k=3)
store.delete(["planet"])
```

Requires `langchain-core` (`pip install langchain-core`). The LangChain tests
skip automatically when it is not installed.
