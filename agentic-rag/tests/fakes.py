"""Scripted stand-ins for LLMs / retrievers so graph control flow is testable offline."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from langchain_core.messages import AIMessage

from agentic_rag.config import Settings
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.schemas import (
    ChunkGrade,
    GroundingVerdict,
    MemoryExtraction,
    RewritePlan,
    RouteDecision,
)
from agentic_rag.retrieval.types import RetrievedChunk


class _Structured:
    def __init__(self, fn: Callable[[str], object]) -> None:
        self.fn = fn

    def invoke(self, prompt, config=None):
        return self.fn(prompt)

    def batch(self, prompts, config=None):
        return [self.fn(p) for p in prompts]


class FakeJudge:
    """`handlers[Schema]` returns that schema instance; calls are counted."""

    def __init__(self, handlers: dict) -> None:
        self.handlers = handlers
        self.calls: dict[str, int] = defaultdict(int)

    def with_structured_output(self, schema):
        def run(prompt):
            self.calls[schema.__name__] += 1
            return self.handlers[schema](prompt, self.calls[schema.__name__])
        return _Structured(run)

    def invoke(self, prompt, config=None):  # summarizer
        return AIMessage("summary of earlier turns")


class FakeChat:
    def __init__(self) -> None:
        self.n = 0

    def invoke(self, prompt, config=None):
        self.n += 1
        return AIMessage(f"answer v{self.n} [1]")


def chunk(i: int, origin="vectorstore") -> RetrievedChunk:
    return RetrievedChunk(id=f"c{i}", text=f"chunk {i} text", source=f"doc{i}.pdf",
                          page=i, origin=origin)


def make_deps(route="vectorstore", relevant=lambda prompt, n: True,
              grounded=lambda n: (True, True), memories=None) -> tuple[Deps, FakeJudge]:
    judge = FakeJudge({
        RouteDecision: lambda p, n: RouteDecision(route=route, standalone_question="Q?",
                                                  reason="test"),
        RewritePlan: lambda p, n: RewritePlan(strategy="multi_query", queries=["q1", "q2"]),
        ChunkGrade: lambda p, n: ChunkGrade(relevant=relevant(p, n)),
        GroundingVerdict: lambda p, n: GroundingVerdict(
            grounded=grounded(n)[0], answers_question=grounded(n)[1],
            unsupported_claims=[] if grounded(n)[0] else ["made-up claim"]),
        MemoryExtraction: lambda p, n: MemoryExtraction(memories=memories or []),
    })
    deps = Deps(
        chat=FakeChat(), judge=judge,
        search=lambda qs, hyde: [chunk(i) for i in range(20)],
        rerank=lambda q, cs, n: cs[:n],
        web=lambda q: [chunk(100, "web"), chunk(101, "web")],
        settings=Settings(_env_file=None),
    )
    return deps, judge
