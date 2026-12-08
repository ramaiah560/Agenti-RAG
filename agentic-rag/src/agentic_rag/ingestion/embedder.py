"""Step 3a - Local dense (BGE via fastembed) + sparse (BM25) embeddings.

The same Embedder is used at query time so ingestion and retrieval stay aligned.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from agentic_rag.config import get_settings


@dataclass
class SparseVec:
    indices: list[int]
    values: list[float]


class Embedder:
    def __init__(self) -> None:
        s = get_settings()
        from fastembed import SparseTextEmbedding, TextEmbedding

        self._sparse = SparseTextEmbedding(model_name=s.sparse_model)
        self._dense_model = TextEmbedding(model_name=s.bge_model)
        self.dim = len(self.dense_query("dimension probe"))

    # documents
    def dense(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._dense_model.embed(texts)]

    def sparse(self, texts: list[str]) -> list[SparseVec]:
        return [SparseVec(e.indices.tolist(), e.values.tolist()) for e in self._sparse.embed(texts)]

    # queries (bge uses an instruction prefix; BM25 query weighting differs)
    def dense_query(self, text: str) -> list[float]:
        return next(self._dense_model.query_embed(text)).tolist()

    def sparse_query(self, text: str) -> SparseVec:
        e = next(self._sparse.query_embed(text))
        return SparseVec(e.indices.tolist(), e.values.tolist())


@lru_cache
def get_embedder() -> Embedder:
    return Embedder()
