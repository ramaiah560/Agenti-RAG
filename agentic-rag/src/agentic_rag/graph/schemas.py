"""Structured outputs for every LLM decision point (no free-text parsing)."""
from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Where to get information for this question."""
    route: Literal["vectorstore", "web_search", "direct"] = Field(
        description="vectorstore: answerable from the indexed documents. "
                    "web_search: needs current/external info not in the documents. "
                    "direct: chit-chat, about the user/conversation itself, or trivially "
                    "answerable without sources.")
    standalone_question: str = Field(
        description="The user's question rewritten to be self-contained using chat history.")
    reason: str


class RewritePlan(BaseModel):
    strategy: Literal["none", "multi_query", "hyde"] = Field(
        description="none: question is already specific. multi_query: ambiguous or "
                    "multi-faceted. hyde: vague / conceptual, phrased unlike the docs.")
    queries: list[str] = Field(description="1-3 search queries. Always include one.")
    hypothetical_document: str | None = Field(
        default=None, description="Only for hyde: a short passage that would answer it.")


class ChunkGrade(BaseModel):
    relevant: bool = Field(description="Does the chunk contain information useful for "
                                       "answering the question?")


class GroundingVerdict(BaseModel):
    grounded: bool = Field(description="Every factual claim is supported by the sources.")
    answers_question: bool = Field(description="The answer actually resolves the question.")
    unsupported_claims: list[str] = Field(default_factory=list)


class ExtractedMemory(BaseModel):
    text: str = Field(description="A durable fact or preference, third person, one sentence.")
    kind: Literal["fact", "preference", "goal"]


class MemoryExtraction(BaseModel):
    memories: list[ExtractedMemory] = Field(
        default_factory=list,
        description="Only NEW durable info about the user worth remembering across sessions. "
                    "Empty if nothing qualifies.")
