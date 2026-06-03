"""Embedding backends.

MockEmbedder: deterministic hashed bag-of-words vectors — no model download, no
network. Shared vocabulary => higher cosine similarity, so on-topic chunks rank
above off-topic ones (enough to validate the retrieval pipeline offline).

LiteLLMEmbedder: real embeddings via LiteLLM, imported lazily.
"""

from __future__ import annotations

import abc
import hashlib
import re

from polymath.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _stable_hash(token: str) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)


class Embedder(abc.ABC):
    def __init__(self, dim: int):
        self.dim = dim

    @abc.abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class MockEmbedder(Embedder):
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(t) for t in texts]

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _tokens(text):
            h = _stable_hash(tok)
            idx = h % self.dim
            sign = 1.0 if (h >> 1) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = sum(v * v for v in vec) ** 0.5
        if norm == 0.0:
            # Avoid zero vector (cosine undefined): tiny deterministic bias.
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class LiteLLMEmbedder(Embedder):
    def __init__(self, dim: int, model: str):
        super().__init__(dim)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        import litellm  # lazy import

        resp = litellm.embedding(model=self.model, input=texts)
        return [item["embedding"] for item in resp["data"]]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embed_backend == "mock":
        return MockEmbedder(dim=settings.embed_dim)
    if settings.embed_backend == "litellm":
        return LiteLLMEmbedder(dim=settings.embed_dim, model=settings.embed_model)
    raise ValueError(f"Unknown POLYMATH_EMBED_BACKEND: {settings.embed_backend!r}")
