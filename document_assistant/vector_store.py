"""Vector storage with a pgvector-ready interface.

``VectorStore`` is the contract the rest of the system depends on.
``InMemoryVectorStore`` is the default implementation (brute-force cosine
search — exact and dependency-free at portfolio/demo scale).
``PgVectorStore`` is an optional stub documenting the production swap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .embeddings import cosine_similarity


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "score": round(self.score, 4),
            "text": self.chunk.text,
        }


@runtime_checkable
class VectorStore(Protocol):
    def add(self, chunks: list[Chunk]) -> None: ...
    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]: ...
    def __len__(self) -> int: ...


class InMemoryVectorStore:
    """Exact brute-force cosine search over chunks held in memory."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        scored = [
            SearchResult(chunk=c, score=cosine_similarity(query_embedding, c.embedding))
            for c in self._chunks
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k] if top_k > 0 else scored

    def __len__(self) -> int:
        return len(self._chunks)


class PgVectorStore:
    """Optional pgvector-backed store (stub — not used by default).

    A production deployment would implement the same ``VectorStore``
    interface on PostgreSQL + pgvector, e.g.:

    * table: ``chunks(id text, doc_id text, title text, body text,
      embedding vector(1536), metadata jsonb)``
    * insert with ``psycopg`` (optional dependency, intentionally not in
      requirements.txt as a required dep)
    * search: ``ORDER BY embedding <=> %(query)s LIMIT %(k)s``
      (pgvector's cosine-distance operator)

    It is left unimplemented here so the default install stays
    standard-library-only. Wire it up by injecting it into
    ``DocumentAssistant(store=PgVectorStore(dsn=...))``.
    """

    def __init__(self, dsn: str):
        self.dsn = dsn

    def add(self, chunks: list[Chunk]) -> None:
        raise NotImplementedError(
            "PgVectorStore is an optional production stub; "
            "install psycopg and implement add/search against pgvector, "
            "or use InMemoryVectorStore."
        )

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        raise NotImplementedError(
            "PgVectorStore is an optional production stub; see class docstring."
        )

    def __len__(self) -> int:
        raise NotImplementedError(
            "PgVectorStore is an optional production stub; see class docstring."
        )
