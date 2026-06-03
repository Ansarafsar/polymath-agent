"""Qdrant vector store wrapper.

Empty URL => in-memory Qdrant (`:memory:`), so retrieval works with no Docker.
Set POLYMATH_QDRANT_URL to point at a real server for persistent corpora.
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from polymath.retrieval.types import RetrievedChunk


class QdrantStore:
    def __init__(self, dim: int, collection: str = "polymath", url: str = ""):
        self.collection = collection
        self.dim = dim
        if url:
            self.client = QdrantClient(url=url)
        else:
            self.client = QdrantClient(location=":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qmodels.VectorParams(
                size=self.dim, distance=qmodels.Distance.COSINE
            ),
        )

    def upsert(self, vectors: list[list[float]], payloads: list[dict]) -> int:
        if len(vectors) != len(payloads):
            raise ValueError("vectors and payloads length mismatch")
        points = [
            qmodels.PointStruct(id=uuid.uuid4().hex, vector=vec, payload=pl)
            for vec, pl in zip(vectors, payloads)
        ]
        if points:
            self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(self, vector: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        out: list[RetrievedChunk] = []
        for h in response.points:
            pl = h.payload or {}
            out.append(
                RetrievedChunk(
                    text=pl.get("text", ""),
                    source=pl.get("source", "unknown"),
                    score=float(h.score),
                    metadata={k: v for k, v in pl.items() if k not in ("text", "source")},
                )
            )
        return out

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count
