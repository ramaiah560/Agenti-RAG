"""Hybrid retrieval: dense + BM25 search (Pinecone or Qdrant RRF).

Supports multiple queries (multi-query rewriting) and an optional HyDE passage:
the HyDE passage drives the dense leg, the literal query drives BM25 (keywords
in a hypothetical answer would add noise to lexical matching).
Results across queries are merged with reciprocal-rank fusion.
"""
from __future__ import annotations

import logging
from collections import defaultdict

from qdrant_client import models

from agentic_rag.config import get_settings
from agentic_rag.ingestion.embedder import get_embedder
from agentic_rag.ingestion.indexer import (
    DENSE,
    SPARSE,
    get_pinecone,
    get_pinecone_index,
    get_qdrant,
)
from agentic_rag.retrieval.types import RetrievedChunk

RRF_K = 60
log = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(self) -> None:
        self.s = get_settings()
        self.embedder = get_embedder()
        self.client = get_qdrant() if self.s.vector_store == "qdrant" else None

    def _search_qdrant(self, query: str, hyde: str | None, k: int,
                       flt: models.Filter | None) -> list[tuple[str, dict]]:
        dense = self.embedder.dense_query(hyde or query)
        sparse = self.embedder.sparse_query(query)
        res = self.client.query_points(
            self.s.qdrant_collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, limit=k, filter=flt),
                models.Prefetch(query=models.SparseVector(indices=sparse.indices,
                                                          values=sparse.values),
                                using=SPARSE, limit=k, filter=flt),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )
        return [(str(p.id), p.payload or {}) for p in res.points]

    def _search_pinecone(self, query: str, hyde: str | None, k: int,
                         flt: dict | None) -> list[tuple[str, dict]]:
        dense = self.embedder.dense_query(hyde or query)
        sparse = self.embedder.sparse_query(query)
        kwargs: dict = {
            "top_k": k,
            "vector": dense,
            "namespace": self.s.pinecone_namespace,
            "include_metadata": True,
        }
        if sparse.indices:
            kwargs["sparse_vector"] = {"indices": sparse.indices, "values": sparse.values}
        if flt is not None:
            kwargs["filter"] = flt
        res = get_pinecone_index(self.s.pinecone_index).query(**kwargs)
        return [(str(m.id), m.metadata or {}) for m in res.matches]

    def _ready(self) -> bool:
        if self.s.vector_store == "pinecone":
            if not get_pinecone().has_index(self.s.pinecone_index):
                log.warning("Pinecone index %r does not exist yet; returning 0 candidates",
                            self.s.pinecone_index)
                return False
            return True
        if self.client is None:
            self.client = get_qdrant()
        if not self.client.collection_exists(self.s.qdrant_collection):
            log.warning("Qdrant collection %r does not exist yet; returning 0 candidates",
                        self.s.qdrant_collection)
            return False
        return True

    def search(self, queries: list[str], hyde: str | None = None, k: int | None = None,
               flt=None) -> list[RetrievedChunk]:
        if not queries or not self._ready():
            return []
        k = k or self.s.retrieve_k
        fused: dict[str, float] = defaultdict(float)
        payloads: dict[str, dict] = {}
        search_one = (self._search_pinecone if self.s.vector_store == "pinecone"
                      else self._search_qdrant)
        for q in queries:
            for rank, (pid, payload) in enumerate(search_one(q, hyde, k, flt)):
                fused[pid] += 1.0 / (RRF_K + rank + 1)
                payloads[pid] = payload
        top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [
            RetrievedChunk(id=pid, score=score, text=payloads[pid].get("text", ""),
                           source=payloads[pid].get("source", "?"),
                           page=payloads[pid].get("page"), section=payloads[pid].get("section"))
            for pid, score in top
        ]
