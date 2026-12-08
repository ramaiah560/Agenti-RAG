"""Step 3b - Vector store indexers (Pinecone hybrid or Qdrant named dense + sparse)."""
from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient, models

from agentic_rag.config import get_settings
from agentic_rag.ingestion.embedder import Embedder
from agentic_rag.ingestion.models import Chunk

DENSE, SPARSE = "dense", "bm25"
log = logging.getLogger(__name__)


@lru_cache
def get_qdrant() -> QdrantClient:
    s = get_settings()
    target = s.qdrant_url.strip()
    if target == ":memory:":
        return QdrantClient(location=":memory:")
    if target.startswith(("http://", "https://")):
        return QdrantClient(url=target, api_key=s.qdrant_api_key or None)
    path = Path(target)
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


@lru_cache
def get_pinecone():
    from pinecone import Pinecone

    return Pinecone()  # reads PINECONE_API_KEY


@lru_cache
def get_pinecone_index(name: str):
    return get_pinecone().Index(name)


class QdrantIndexer:
    def __init__(self, embedder: Embedder, client: QdrantClient | None = None) -> None:
        self.client = client or get_qdrant()
        self.embedder = embedder
        self.collection = get_settings().qdrant_collection
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.embedder.dim,
                                                       distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in ("source", "doc_hash", "section"):
            self.client.create_payload_index(self.collection, field,
                                             models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], batch: int = 64) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            texts = [c.text for c in part]
            dense, sparse = self.embedder.dense(texts), self.embedder.sparse(texts)
            points = [
                models.PointStruct(
                    id=str(uuid.UUID(c.chunk_id[:32])),
                    vector={DENSE: d,
                            SPARSE: models.SparseVector(indices=s.indices, values=s.values)},
                    payload=c.payload(),
                )
                for c, d, s in zip(part, dense, sparse)
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    def delete_source(self, source: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="source", match=models.MatchValue(value=source))])),
        )


class PineconeIndexer:
    def __init__(self, embedder: Embedder) -> None:
        s = get_settings()
        self.embedder = embedder
        self.index_name = s.pinecone_index
        self.namespace = s.pinecone_namespace
        self._ensure_index(s.pinecone_cloud, s.pinecone_region)
        self.index = get_pinecone_index(self.index_name)

    def _ensure_index(self, cloud: str, region: str) -> None:
        from pinecone import ServerlessSpec

        pc = get_pinecone()
        if pc.has_index(self.index_name):
            return
        log.info("Creating Pinecone serverless index %r (dim=%d, metric=dotproduct)",
                 self.index_name, self.embedder.dim)
        pc.create_index(
            name=self.index_name,
            dimension=self.embedder.dim,
            metric="dotproduct",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )

    def upsert(self, chunks: list[Chunk], batch: int = 64) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            texts = [c.text for c in part]
            dense, sparse = self.embedder.dense(texts), self.embedder.sparse(texts)
            vectors = []
            for c, d, s in zip(part, dense, sparse):
                rec: dict = {
                    "id": str(uuid.UUID(c.chunk_id[:32])),
                    "values": d,
                    "metadata": {k: v for k, v in c.payload().items() if v is not None},
                }
                if s.indices:
                    rec["sparse_values"] = {"indices": s.indices, "values": s.values}
                vectors.append(rec)
            self.index.upsert(vectors=vectors, namespace=self.namespace)

    def delete_source(self, source: str) -> None:
        try:
            self.index.delete(filter={"source": {"$eq": source}}, namespace=self.namespace)
        except Exception as exc:
            if "Namespace not found" not in str(exc) and "404" not in str(exc):
                raise


def get_indexer(embedder: Embedder):
    if get_settings().vector_store == "pinecone":
        return PineconeIndexer(embedder)
    return QdrantIndexer(embedder)
