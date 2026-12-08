"""Box 4 - Hybrid retrieval (top 20, BM25 + dense, RRF) -> rerank (top 5).
Plus the Tavily web search node used by the router and as a fallback."""
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.state import AgentState


def make_retrieve(deps: Deps):
    def retrieve(state: AgentState):
        candidates = deps.search(state["queries"], state.get("hyde"))
        top = deps.rerank(state["standalone_question"], candidates, deps.settings.rerank_top_n)
        return {"candidates": top, "path": [f"retrieve:{len(candidates)}->{len(top)}"]}

    return retrieve


def make_web(deps: Deps):
    def web_search(state: AgentState):
        results = deps.web(state["standalone_question"])
        return {"candidates": results, "web_fallback_used": True,
                "path": [f"web:{len(results)}"]}

    return web_search
