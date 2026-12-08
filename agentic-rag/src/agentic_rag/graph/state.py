"""Graph state.

Two kinds of fields:
  * thread-persistent (messages, summary) - survive across turns via the checkpointer
  * per-turn scratch (everything else) - reset by the `recall` node at the start of each turn
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from agentic_rag.retrieval.types import RetrievedChunk

Route = Literal["vectorstore", "web_search", "direct"]


class AgentState(TypedDict, total=False):
    # --- persistent across turns (short-term memory) ---
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str

    # --- per-turn ---
    question: str                       # latest user message, raw
    standalone_question: str            # rewritten to be self-contained given history
    memories: list[str]                 # long-term facts recalled for this user
    route: Route
    queries: list[str]                  # multi-query expansions
    hyde: str | None                    # hypothetical document (HyDE)
    candidates: list[RetrievedChunk]    # reranked top-N
    relevant: list[RetrievedChunk]      # survived the grader
    web_fallback_used: bool
    rewrite_feedback: str | None        # why the last retrieval failed
    answer: str
    grounding_feedback: str | None      # unsupported claims, fed back to generator
    grounded: bool
    answers_question: bool
    retrieval_attempts: int             # 1 + number of rewrite loops
    generation_attempts: int            # 1 + number of regenerate loops
    path: Annotated[list[str], operator.add]   # node trace, for eval/debugging


def turn_reset(question: str) -> dict:
    return {
        "question": question, "standalone_question": question, "memories": [],
        "route": "vectorstore", "queries": [], "hyde": None, "candidates": [],
        "relevant": [], "web_fallback_used": False, "rewrite_feedback": None,
        "answer": "", "grounding_feedback": None, "grounded": False,
        "answers_question": False, "retrieval_attempts": 0, "generation_attempts": 0,
    }
