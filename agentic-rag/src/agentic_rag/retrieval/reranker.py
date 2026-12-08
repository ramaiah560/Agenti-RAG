"""Cross-encoder reranking: top-20 hybrid candidates -> top-5."""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from agentic_rag.config import get_settings
from agentic_rag.retrieval.types import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk],
               top_n: int) -> list[RetrievedChunk]: ...


class BGEReranker:
    def __init__(self, model: str) -> None:
        self._model_name = model
        self._m = None

    def rerank(self, query, chunks, top_n):
        if not chunks:
            return []
        if self._m is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._m = TextCrossEncoder(model_name=self._model_name)
        scores = list(self._m.rerank(query, [c.text for c in chunks]))
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[:top_n]
        return [c.model_copy(update={"score": float(s)}) for c, s in ranked]


class CohereReranker:
    def __init__(self, model: str) -> None:
        import cohere

        self._c, self._model = cohere.ClientV2(), model

    def rerank(self, query, chunks, top_n):
        if not chunks:
            return []
        res = self._c.rerank(model=self._model, query=query,
                             documents=[c.text for c in chunks], top_n=top_n)
        return [chunks[r.index].model_copy(update={"score": r.relevance_score})
                for r in res.results]


@lru_cache
def get_reranker() -> Reranker:
    s = get_settings()
    return (CohereReranker(s.cohere_rerank_model) if s.rerank_provider == "cohere"
            else BGEReranker(s.bge_reranker))
