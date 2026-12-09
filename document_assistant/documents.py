"""Loading sample / enterprise documents from disk."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source: str


def _title_for(path: Path, text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
        if line:
            return line[:80]
    return path.stem.replace("-", " ").title()


def load_documents(data_dir: str | Path) -> list[Document]:
    root = Path(data_dir)
    docs: list[Document] = []
    if not root.exists():
        return docs
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            text = path.read_text(encoding="utf-8")
            docs.append(Document(
                doc_id=path.stem,
                title=_title_for(path, text),
                text=text,
                source=str(path),
            ))
    return docs
