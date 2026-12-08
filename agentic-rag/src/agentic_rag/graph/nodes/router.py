"""Box 2 - Query router: vectorstore | web_search | direct (structured output)."""
from agentic_rag.graph import prompts
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.nodes import _fmt
from agentic_rag.graph.schemas import RouteDecision
from agentic_rag.graph.state import AgentState
from agentic_rag.llm import structured


def make(deps: Deps):
    llm = structured(deps.judge, RouteDecision)

    def router(state: AgentState):
        d: RouteDecision = llm.invoke(prompts.ROUTER.format(
            kb_description=deps.kb_description,
            memories=_fmt.memories(state.get("memories", [])),
            summary=state.get("summary") or "(none)",
            history=_fmt.history(state["messages"]),
            question=state["question"],
        ))
        return {"route": d.route, "standalone_question": d.standalone_question,
                "path": [f"router:{d.route}"]}

    return router
