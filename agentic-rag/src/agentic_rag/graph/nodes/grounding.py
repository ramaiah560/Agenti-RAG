"""Box 8 - Grounding check: claims supported? question answered?"""
from agentic_rag.graph import prompts
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.nodes import _fmt
from agentic_rag.graph.schemas import GroundingVerdict
from agentic_rag.graph.state import AgentState
from agentic_rag.llm import structured


def make(deps: Deps):
    llm = structured(deps.judge, GroundingVerdict)

    def grounding_check(state: AgentState):
        v: GroundingVerdict = llm.invoke(prompts.GROUNDING.format(
            context=_fmt.context(state.get("relevant", [])),
            question=state["standalone_question"],
            answer=state["answer"],
        ))
        return {
            # If the answer is grounded but misses the question, the retrieval was the
            # problem, so the edge may send us back to the rewriter with this hint.
            "rewrite_feedback": (None if v.answers_question else
                                 "Sources retrieved did not let the assistant answer it."),
            "grounded": v.grounded,
            "answers_question": v.answers_question,
            "grounding_feedback": "\n".join(f"- {c}" for c in v.unsupported_claims) or None,
            "path": [(f"ground:{'ok' if v.grounded else 'fail'}/"
                     f"{'ans' if v.answers_question else 'noans'}")],
        }

    return grounding_check
