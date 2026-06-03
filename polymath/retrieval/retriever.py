"""Retriever: ties embedder + Qdrant store (+ optional web) into one API.

ingest() chunks/embeds/stores documents; retrieve() returns ranked chunks with
optional keyword reranking and an optional web second-retriever merge.
"""

from __future__ import annotations

from polymath.config import Settings
from polymath.retrieval.chunking import chunk_text
from polymath.retrieval.embeddings import Embedder, build_embedder
from polymath.retrieval.store import QdrantStore
from polymath.retrieval.types import Document, RetrievedChunk
from polymath.retrieval.web import WebRetriever


def _keyword_overlap(query: str, text: str) -> float:
    q = set(query.lower().split())
    if not q:
        return 0.0
    t = set(text.lower().split())
    return len(q & t) / len(q)


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: QdrantStore,
        web: WebRetriever | None = None,
        default_top_k: int = 5,
    ):
        self.embedder = embedder
        self.store = store
        self.web = web
        self.default_top_k = default_top_k

    @classmethod
    def from_settings(cls, settings: Settings) -> "Retriever":
        embedder = build_embedder(settings)
        store = QdrantStore(
            dim=embedder.dim,
            collection=settings.qdrant_collection,
            url=settings.qdrant_url,
        )
        web = WebRetriever(api_key=settings.tavily_api_key)
        return cls(embedder, store, web=web, default_top_k=settings.retrieval_top_k)

    def ingest(
        self, documents: list[Document], chunk_size: int = 200, overlap: int = 40
    ) -> int:
        vectors: list[list[float]] = []
        payloads: list[dict] = []
        for doc in documents:
            chunks = chunk_text(doc.text, chunk_size=chunk_size, overlap=overlap)
            for i, ch in enumerate(chunks):
                payloads.append(
                    {"text": ch, "source": doc.source, "chunk_index": i, **doc.metadata}
                )
        if not payloads:
            return 0
        vectors = self.embedder.embed([p["text"] for p in payloads])
        return self.store.upsert(vectors, payloads)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
        use_web: bool = False,
    ) -> list[RetrievedChunk]:
        k = top_k or self.default_top_k
        # Over-fetch when reranking so the keyword boost has room to reorder.
        fetch_k = k * 3 if rerank else k
        qvec = self.embedder.embed_one(query)
        results = self.store.search(qvec, top_k=fetch_k)

        if use_web and self.web is not None and self.web.enabled:
            results = results + self.web.retrieve(query, top_k=k)

        if rerank:
            results.sort(
                key=lambda c: 0.7 * c.score + 0.3 * _keyword_overlap(query, c.text),
                reverse=True,
            )
        return results[:k]
