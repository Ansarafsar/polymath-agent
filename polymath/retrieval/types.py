"""Shared retrieval data types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Document:
    """A source document to ingest."""

    text: str
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """A chunk returned from retrieval, with provenance for citation."""

    text: str
    source: str
    score: float
    metadata: dict = field(default_factory=dict)
