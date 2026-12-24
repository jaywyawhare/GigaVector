"""LangChain ``VectorStore`` backed by a remote GigaVector server.

Embeddings are computed client-side (by any LangChain ``Embeddings``); vectors
and metadata are stored/queried over the GigaVector REST API. The document text
is kept under a metadata key so ``similarity_search`` can reconstruct Documents.

    from langchain_openai import OpenAIEmbeddings  # any Embeddings
    from gigavector_langchain import GigaVectorStore

    store = GigaVectorStore.from_texts(
        ["hello", "world"], OpenAIEmbeddings(),
        base_url="http://localhost:8080", api_key="secret",
    )
    docs = store.similarity_search("hello", k=3)
"""

from __future__ import annotations

import uuid
from typing import Any, Iterable, Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from gigavector import GigaVector, Distance


class GigaVectorStore(VectorStore):
    def __init__(self, client: GigaVector, embedding: Embeddings, *,
                 text_key: str = "text", distance: str = Distance.COSINE):
        self._client = client
        self._embedding = embedding
        self._text_key = text_key
        self._distance = distance

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    def add_texts(self, texts: Iterable[str], metadatas: list[dict] | None = None, *,
                  ids: list[str] | None = None, **kwargs: Any) -> list[str]:
        """Store the texts under ``ids``, replacing texts already stored under them."""
        texts = list(texts)
        ids = [i or uuid.uuid4().hex for i in ids] if ids else [uuid.uuid4().hex for _ in texts]
        if len(ids) != len(texts) or (metadatas and len(metadatas) != len(texts)):
            raise ValueError("ids and metadatas must be as long as texts")
        items = []
        for i, vec in enumerate(self._embedding.embed_documents(texts)):
            md = {**(metadatas[i] if metadatas else {}), self._text_key: texts[i]}
            items.append({"id": ids[i], "data": vec, "metadata": {k: str(v) for k, v in md.items()}})
        for start in range(0, len(items), 1000):
            resp = self._client.upsert(items[start:start + 1000])
            if resp.get("failed"):
                raise RuntimeError(f"gigavector refused {resp['failed']} texts: {resp['errors'][0]['error']}")
        return ids

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool:
        if not ids:
            return False
        return not self._client.delete(ids)["missing"]

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        if not ids:
            return []
        rows = self._client.fetch(ids, include_vectors=False)["vectors"]
        return [self._document(row) for row in rows]

    def _document(self, row: dict) -> Document:
        md = dict(row.get("metadata") or {})
        return Document(id=row.get("id"), page_content=md.pop(self._text_key, ""), metadata=md)

    def similarity_search_by_vector(self, embedding: list[float], k: int = 4,
                                    **kwargs: Any) -> list[Document]:
        hits = self._client.search(embedding, k, self._distance, filter=kwargs.get("filter"))
        return [self._document(h) for h in hits]

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Document]:
        return self.similarity_search_by_vector(self._embedding.embed_query(query), k, **kwargs)

    @classmethod
    def from_texts(cls, texts: list[str], embedding: Embeddings,
                   metadatas: list[dict] | None = None, *, ids: list[str] | None = None,
                   base_url: str = "http://localhost:8080", api_key: str | None = None,
                   collection: str | None = None, **kwargs: Any) -> "GigaVectorStore":
        client = GigaVector(base_url, api_key=api_key, collection=collection)
        store = cls(client, embedding, **kwargs)
        store.add_texts(texts, metadatas, ids=ids)
        return store
