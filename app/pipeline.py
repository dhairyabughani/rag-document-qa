"""High-level pipeline tying ingestion, retrieval and generation together."""
from __future__ import annotations

from pathlib import Path

from .generator import generate
from .ingest import chunk_file
from .retriever import HybridRetriever


class RAGPipeline:
    def __init__(self, chunk_strategy: str = "recursive", chunk_size: int = 800, overlap: int = 120):
        self.retriever = HybridRetriever()
        self.chunk_strategy = chunk_strategy
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.documents: list[str] = []

    def ingest(self, path: str | Path) -> int:
        chunks = chunk_file(path, self.chunk_strategy, self.chunk_size, self.overlap)
        if chunks:
            self.retriever.add(chunks)
            self.documents.append(Path(path).name)
        return len(chunks)

    def ask(self, question: str, top_k: int = 5, mode: str = "hybrid_rerank", provider: str | None = None) -> dict:
        hits = self.retriever.search(question, top_k=top_k, mode=mode)
        contexts = [c for c, _ in hits]
        answer = generate(question, contexts, provider) if contexts else "No documents indexed yet."
        return {
            "answer": answer,
            "sources": [
                {"id": i + 1, "source": c.source, "page": c.page, "score": round(s, 4), "text": c.text}
                for i, (c, s) in enumerate(hits)
            ],
        }
