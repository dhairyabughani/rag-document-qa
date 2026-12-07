"""Hybrid retrieval: BM25 + dense (FAISS) fused with Reciprocal Rank Fusion,
followed by optional cross-encoder re-ranking."""
from __future__ import annotations

import re

import numpy as np

from .ingest import Chunk

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. Each ranking is a list of doc indices, best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        rerank_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.embed_model_name = embed_model
        self.rerank_model_name = rerank_model
        self._embedder = None
        self._reranker = None
        self.chunks: list[Chunk] = []
        self._bm25 = None
        self._index = None

    # lazy model loading keeps import fast and tests light
    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None and self.rerank_model_name:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.rerank_model_name)
        return self._reranker

    def add(self, chunks: list[Chunk]) -> None:
        import faiss
        from rank_bm25 import BM25Okapi

        offset = len(self.chunks)
        for i, c in enumerate(chunks):
            c.chunk_id = offset + i
        self.chunks.extend(chunks)
        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

        # Re-embed everything for simplicity (fine for small/medium corpora).
        emb = self.embedder.encode(
            [c.text for c in self.chunks], normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        self._index = faiss.IndexFlatIP(emb.shape[1])
        self._index.add(emb)

    def _bm25_rank(self, query: str, n: int) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        return list(np.argsort(scores)[::-1][:n])

    def _dense_rank(self, query: str, n: int) -> list[int]:
        q = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        _, idx = self._index.search(q, min(n, len(self.chunks)))
        return [int(i) for i in idx[0] if i >= 0]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        candidates: int = 20,
    ) -> list[tuple[Chunk, float]]:
        """mode: 'bm25' | 'dense' | 'hybrid' | 'hybrid_rerank'."""
        if not self.chunks:
            return []
        if mode == "bm25":
            ids = self._bm25_rank(query, top_k)
            return [(self.chunks[i], 0.0) for i in ids]
        if mode == "dense":
            ids = self._dense_rank(query, top_k)
            return [(self.chunks[i], 0.0) for i in ids]

        fused = rrf_fuse([self._bm25_rank(query, candidates), self._dense_rank(query, candidates)])
        if mode == "hybrid" or self.reranker is None:
            return [(self.chunks[i], s) for i, s in fused[:top_k]]

        cand_ids = [i for i, _ in fused[:candidates]]
        scores = self.reranker.predict([(query, self.chunks[i].text) for i in cand_ids])
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[cand_ids[j]], float(scores[j])) for j in order]
