"""Short-term (checkpointer) + long-term (store) persistence.

* Postgres mode (default): PostgresSaver (thread_id) + PostgresStore w/ pgvector (user_id).
* Memory mode (POSTGRES_URI=memory): InMemorySaver + InMemoryStore for local testing without Postgres.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore

from agentic_rag.config import get_settings
from agentic_rag.ingestion.embedder import get_embedder


class _BGEEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return get_embedder().dense(texts)

    def embed_query(self, text: str) -> list[float]:
        return get_embedder().dense_query(text)


def _memory_index() -> dict:
    emb = get_embedder()
    return {"dims": emb.dim, "embed": _BGEEmbeddings(), "fields": ["text"]}


@contextmanager
def postgres_persistence() -> Iterator[tuple[BaseCheckpointSaver, BaseStore]]:
    s = get_settings()
    index = _memory_index()
    if s.postgres_uri.strip().lower() == "memory":
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.store.memory import InMemoryStore

        yield InMemorySaver(), InMemoryStore(index=index)
        return

    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore
    from psycopg_pool import ConnectionPool

    with ConnectionPool(
        conninfo=s.postgres_uri, max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    ) as pool:
        checkpointer = PostgresSaver(pool)
        store = PostgresStore(pool, index=index)
        checkpointer.setup()   # idempotent migrations
        store.setup()
        yield checkpointer, store
