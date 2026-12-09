"""Document chunking.

Splits long documents into overlapping, paragraph-aware chunks suitable
for embedding and retrieval. Pure standard library, fully deterministic.
"""
from __future__ import annotations

import re


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split *text* into chunks of at most ~*chunk_size* characters.

    Paragraphs are kept together where possible; a single paragraph longer
    than ``chunk_size`` is hard-split with ``overlap`` characters carried
    into the next chunk so context is not lost at boundaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    if not text or not text.strip():
        return []

    chunks: list[str] = []
    current = ""

    def flush(piece: str) -> None:
        if piece.strip():
            chunks.append(piece.strip())

    for para in _split_paragraphs(text):
        if len(para) > chunk_size:
            # Flush whatever is buffered, then hard-split this paragraph.
            flush(current)
            current = ""
            start = 0
            while start < len(para):
                end = start + chunk_size
                flush(para[start:end])
                if end >= len(para):
                    break
                start = end - overlap
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            flush(current)
            current = para
    flush(current)
    return chunks
