"""Document loading and chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None = None
    chunk_id: int = 0
    meta: dict = field(default_factory=dict)


def load_document(path: str | Path) -> list[tuple[str, int | None]]:
    """Return a list of (text, page_number) tuples. page is None for plain text."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]
    if suffix in {".txt", ".md"}:
        return [(path.read_text(encoding="utf-8", errors="ignore"), None)]
    raise ValueError(f"Unsupported file type: {suffix}")


_SEPARATORS = ["\n\n", "\n", ". ", " "]


def recursive_split(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text on the largest separator that keeps pieces under chunk_size,
    then merge small pieces with overlap (recursive character splitting)."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    def split(t: str, seps: list[str]) -> list[str]:
        if len(t) <= chunk_size:
            return [t]
        if not seps:  # hard split as a last resort
            return [t[i : i + chunk_size] for i in range(0, len(t), chunk_size)]
        sep, rest = seps[0], seps[1:]
        parts = t.split(sep)
        out: list[str] = []
        for p in parts:
            if len(p) > chunk_size:
                out.extend(split(p, rest))
            elif p.strip():
                out.append(p)
        return out

    pieces = split(text, _SEPARATORS)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) + 1 <= chunk_size:
            current = f"{current} {piece}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def fixed_split(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Naive fixed-window baseline for chunking comparison."""
    step = max(1, chunk_size - overlap)
    return [text[i : i + chunk_size] for i in range(0, len(text), step) if text[i : i + chunk_size].strip()]


STRATEGIES = {"recursive": recursive_split, "fixed": fixed_split}


def chunk_file(path: str | Path, strategy: str = "recursive", chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    splitter = STRATEGIES[strategy]
    chunks: list[Chunk] = []
    for text, page in load_document(path):
        for piece in splitter(text, chunk_size, overlap):
            chunks.append(Chunk(text=piece, source=Path(path).name, page=page))
    for i, c in enumerate(chunks):
        c.chunk_id = i
    return chunks
