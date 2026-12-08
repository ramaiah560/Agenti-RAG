"""Assemble the Agentic RAG StateGraph.

recall -> router -+-> rewrite -> retrieve -> grade -+-> build_context -> generate -> ground -+-> respond
                  |      ^                         |                       ^              |
                  |      +-------- loop 1 ---------+                       +--- loop 2 ---+
                  |                                +-> web_search -> grade
                  +-> web_search -> grade
                  +-> direct_answer -> respond
respond -> memory_writer -> summarize -> END
"""
from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from agentic_rag.graph import edges
from agentic_rag.graph.deps import Deps, default_deps
from agentic_rag.graph.nodes import (
    finalize,
    generate,
    grader,
    grounding,
    recall,
    retrieve,
    rewriter,
    router,
)
from agentic_rag.graph.state import AgentState


def build_graph(deps: Deps | None = None,
                checkpointer: BaseCheckpointSaver | None = None,
                store: BaseStore | None = None):
    deps = deps or default_deps()
    s = deps.settings
    g = StateGraph(AgentState)

    g.add_node("recall", recall.make(deps))
    g.add_node("router", router.make(deps))
    g.add_node("rewrite", rewriter.make(deps))
    g.add_node("retrieve", retrieve.make_retrieve(deps))
    g.add_node("web_search", retrieve.make_web(deps))
    g.add_node("grade", grader.make(deps))
    g.add_node("build_context", generate.make_context_builder(deps))
    g.add_node("generate", generate.make_generator(deps))
    g.add_node("direct_answer", generate.make_direct(deps))
    g.add_node("ground", grounding.make(deps))
    g.add_node("respond", finalize.make_respond(deps))
    g.add_node("memory_writer", finalize.make_memory_writer(deps))
    g.add_node("summarize", finalize.make_summarizer(deps))

    g.add_edge(START, "recall")
    g.add_edge("recall", "router")
    g.add_conditional_edges("router", edges.after_router,
                            ["rewrite", "web_search", "direct_answer"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_edge("web_search", "grade")
    g.add_conditional_edges("grade", edges.make_after_grade(s),
                            ["build_context", "rewrite", "web_search"])
    g.add_edge("build_context", "generate")
    g.add_edge("generate", "ground")
    g.add_conditional_edges("ground", edges.make_after_grounding(s),
                            ["respond", "generate", "rewrite"])
    g.add_edge("direct_answer", "respond")
    g.add_edge("respond", "memory_writer")
    g.add_edge("memory_writer", "summarize")
    g.add_edge("summarize", END)

    return g.compile(checkpointer=checkpointer, store=store)
