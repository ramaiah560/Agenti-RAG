"""Everything a node needs from the outside world, injected once at build time.
Swap any field for a fake in tests (see tests/test_graph_flow.py)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel

from agentic_rag.config import Settings, get_settings
from agentic_rag.retrieval.types import RetrievedChunk


@dataclass
class Deps:
    chat: BaseChatModel                 # generator
    judge: BaseChatModel                # router / rewriter / grader / grounding / memory
    search: Callable[[list[str], str | None], list[RetrievedChunk]]   # hybrid (queries, hyde)
    rerank: Callable[[str, list[RetrievedChunk], int], list[RetrievedChunk]]
    web: Callable[[str], list[RetrievedChunk]]
    settings: Settings = field(default_factory=get_settings)
    kb_description: str = "the organisation's internal documents (PDF, HTML, DOCX)."


def default_deps() -> Deps:
    from agentic_rag.llm import chat_llm, judge_llm
    from agentic_rag.retrieval.hybrid import HybridRetriever
    from agentic_rag.retrieval.reranker import get_reranker
    from agentic_rag.retrieval.web_search import web_search

    retriever, reranker = HybridRetriever(), get_reranker()
    return Deps(
        chat=chat_llm(), judge=judge_llm(),
        search=lambda qs, hyde: retriever.search(qs, hyde=hyde),
        rerank=reranker.rerank,
        web=web_search,
    )
