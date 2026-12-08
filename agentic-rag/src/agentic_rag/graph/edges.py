"""Conditional edges. These functions ARE the agent's control policy -
keep them pure (state in, node name out) so they're trivially unit-testable."""
from agentic_rag.config import Settings
from agentic_rag.graph.state import AgentState


def after_router(state: AgentState) -> str:
    return {"vectorstore": "rewrite", "web_search": "web_search",
            "direct": "direct_answer"}[state["route"]]


def make_after_grade(s: Settings):
    def after_grade(state: AgentState) -> str:
        if state.get("relevant"):
            return "build_context"
        # Loop 1 (dashed): nothing relevant -> rewrite query, at most `max_rewrites` times.
        if (not state.get("web_fallback_used")
                and state.get("retrieval_attempts", 0) < 1 + s.max_rewrites):
            return "rewrite"
        # Rewrites exhausted -> Tavily fallback, once.
        if not state.get("web_fallback_used"):
            return "web_search"
        # Even the web had nothing: generate anyway; the prompt makes it say "not found".
        return "build_context"

    return after_grade


def make_after_grounding(s: Settings):
    def after_grounding(state: AgentState) -> str:
        if state.get("grounded") and state.get("answers_question"):
            return "respond"
        # Loop 2 (dashed): unsupported claims -> regenerate with feedback.
        if (not state.get("grounded")
                and state.get("generation_attempts", 0) < 1 + s.max_regenerations):
            return "generate"
        # Grounded but doesn't answer -> retrieval missed; try another rewrite if budget left.
        if (state.get("grounded") and not state.get("answers_question")
                and state.get("route") == "vectorstore"
                and not state.get("web_fallback_used")
                and state.get("retrieval_attempts", 0) < 1 + s.max_rewrites):
            return "rewrite"
        return "respond"   # out of budget: ship with a caveat (added in `respond`)

    return after_grounding
