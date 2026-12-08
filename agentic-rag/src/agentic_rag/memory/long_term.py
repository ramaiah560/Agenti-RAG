"""Long-term memory operations over a LangGraph BaseStore.

Namespace: ("memories", user_id). Each item: {"text", "kind", "created_at"}.
Swap this module for Mem0 if you prefer its managed extraction/dedup.
"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime

from langgraph.store.base import BaseStore


def ns(user_id: str) -> tuple[str, str]:
    return ("memories", user_id)


def recall(store: BaseStore | None, user_id: str, query: str, k: int) -> list[str]:
    if store is None or not user_id:
        return []
    return [item.value["text"] for item in store.search(ns(user_id), query=query, limit=k)]


def remember(store: BaseStore | None, user_id: str, text: str, kind: str) -> None:
    if store is None or not user_id:
        return
    # Cheap dedup: skip if a near-identical memory already exists.
    hits = store.search(ns(user_id), query=text, limit=1)
    if hits and hits[0].score is not None and hits[0].score > 0.92:
        return
    store.put(ns(user_id), str(uuid.uuid4()), {
        "text": text, "kind": kind,
        "created_at": datetime.now(UTC).isoformat(),
    })
