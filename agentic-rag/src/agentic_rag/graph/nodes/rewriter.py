"""Box 3 - Query rewriter: passthrough, multi-query or HyDE.
On a loop-back from the grader it receives the failed queries as feedback."""
from agentic_rag.graph import prompts
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.schemas import RewritePlan
from agentic_rag.graph.state import AgentState
from agentic_rag.llm import structured


def make(deps: Deps):
    llm = structured(deps.judge, RewritePlan)
    n = deps.settings.multi_query_n

    def rewriter(state: AgentState):
        q = state["standalone_question"]
        feedback = ""
        if state.get("rewrite_feedback"):
            feedback = prompts.REWRITE_FEEDBACK.format(
                previous="\n".join(state.get("queries", [])),
                reason=state["rewrite_feedback"])
        plan: RewritePlan = llm.invoke(prompts.REWRITER.format(question=q, feedback=feedback))

        queries = [x for x in plan.queries if x.strip()][:n] or [q]
        if plan.strategy == "none" and not feedback:
            queries = [q]
        return {
            "queries": queries,
            "hyde": plan.hypothetical_document if plan.strategy == "hyde" else None,
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            "grounding_feedback": None,
            "path": [f"rewrite:{plan.strategy}"],
        }

    return rewriter
