"""Retrieval-augmented generation (RAG) pipeline.

Indexing:  load documents -> chunk -> embed -> store.
Querying:  embed the question -> retrieve top-k chunks -> compose an
           extractive, cited answer from the retrieved text.

The answer step is deliberately extractive (no LLM call required), so the
whole pipeline runs offline and deterministically. In a deployment with an
LLM available, the retrieved chunks and citations produced here are exactly
what you would pass as context to the model.
"""
from __future__ import annotations

import re
from pathlib import Path

from .chunking import chunk_text
from .documents import Document, load_documents
from .embeddings import HashingEmbedder, get_embedder, tokenize
from .vector_store import Chunk, InMemoryVectorStore, SearchResult

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class DocumentAssistant:
    def __init__(self, data_dir: str | Path, embedder=None, store=None,
                 chunk_size: int = 500, overlap: int = 80):
        self.data_dir = Path(data_dir)
        self.embedder = embedder or get_embedder()
        self.store = store or InMemoryVectorStore()
        self.documents: list[Document] = load_documents(self.data_dir)
        self._index(chunk_size=chunk_size, overlap=overlap)

    def _index(self, chunk_size: int, overlap: int) -> None:
        chunks: list[Chunk] = []
        for doc in self.documents:
            for i, piece in enumerate(chunk_text(doc.text, chunk_size, overlap)):
                chunks.append(Chunk(
                    chunk_id=f"{doc.doc_id}#{i}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=piece,
                    embedding=self.embedder.embed(piece),
                    metadata={"source": doc.source},
                ))
        if chunks:
            self.store.add(chunks)

    # -- tools ------------------------------------------------------------
    def list_documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        # Count chunks per document from the store when available.
        for doc in self.documents:
            counts[doc.doc_id] = 0
        store_chunks = getattr(self.store, "_chunks", [])
        for c in store_chunks:
            counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
        return [
            {"doc_id": d.doc_id, "title": d.title, "source": d.source,
             "characters": len(d.text), "chunks": counts.get(d.doc_id, 0)}
            for d in self.documents
        ]

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not query or not query.strip():
            return []
        results: list[SearchResult] = self.store.search(self.embedder.embed(query), top_k=top_k)
        return [r.to_dict() for r in results if r.score > 0]

    def ask(self, question: str, top_k: int = 4) -> dict:
        results = self.search(question, top_k=top_k)
        if not results:
            return {
                "question": question,
                "answer": "No relevant passages were found in the indexed documents.",
                "citations": [],
            }
        q_terms = set(tokenize(question))
        sentences: list[str] = []
        for hit in results:
            for sent in _SENTENCE_RE.split(hit["text"].replace("\n", " ")):
                sent = sent.strip()
                if not sent or sent.startswith("#"):
                    continue
                if "fictional" in sent.lower() or "sample data" in sent.lower():
                    continue
                if q_terms & set(tokenize(sent)):
                    sentences.append(sent)
            if len(sentences) >= 4:
                break
        if not sentences:
            sentences = [results[0]["text"].replace("\n", " ")[:300].strip()]
        answer = " ".join(sentences[:4])
        citations = [
            {"doc_id": h["doc_id"], "title": h["title"],
             "chunk_id": h["chunk_id"], "score": h["score"]}
            for h in results
        ]
        return {"question": question, "answer": answer, "citations": citations}
