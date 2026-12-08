"""Tavily web search fallback (used by the router and when retrieval keeps failing)."""
from __future__ import annotations

import logging
from functools import lru_cache

from agentic_rag.config import has_env_key
from agentic_rag.retrieval.types import RetrievedChunk

log = logging.getLogger(__name__)


@lru_cache
def _client():
    from tavily import TavilyClient

    return TavilyClient()  # reads TAVILY_API_KEY


def web_search(query: str, k: int = 5) -> list[RetrievedChunk]:
    if not has_env_key("TAVILY_API_KEY"):
        log.warning("TAVILY_API_KEY is not configured; skipping web search")
        return []
    try:
        res = _client().search(query=query, max_results=k, search_depth="advanced")
    except Exception as exc:  # noqa: BLE001
        log.warning("Tavily web search failed (%s); returning empty results", exc)
        return []
    return [
        RetrievedChunk(id=r["url"], text=r.get("content", ""), source=r["url"],
                       section=r.get("title"), score=float(r.get("score", 0)), origin="web")
        for r in res.get("results", [])
    ]
