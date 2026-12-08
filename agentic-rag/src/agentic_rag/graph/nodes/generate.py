"""Box 6 - Context builder, Box 7 - Generator (with citations), direct answers."""
from agentic_rag.graph import prompts
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.nodes import _fmt
from agentic_rag.graph.state import AgentState
from agentic_rag.llm import msg_text


def make_context_builder(deps: Deps):
    def build_context(state: AgentState):
        # Deduplicate (multi-query can surface the same chunk twice) and keep rerank order.
        seen, kept = set(), []
        for c in state.get("relevant", []):
            if c.id not in seen:
                seen.add(c.id)
                kept.append(c)
        return {"relevant": kept, "path": [f"context:{len(kept)}"]}

    return build_context


def make_generator(deps: Deps):
    def generate(state: AgentState):
        feedback = ""
        if state.get("grounding_feedback"):
            feedback = prompts.GENERATOR_FEEDBACK.format(claims=state["grounding_feedback"])
        msg = deps.chat.invoke(prompts.GENERATOR.format(
            memories=_fmt.memories(state.get("memories", [])),
            summary=state.get("summary") or "(none)",
            context=_fmt.context(state.get("relevant", [])),
            question=state["standalone_question"],
            feedback=feedback,
        ))
        n = state.get("generation_attempts", 0) + 1
        return {"answer": msg_text(msg), "generation_attempts": n, "path": [f"generate#{n}"]}

    return generate


def make_direct(deps: Deps):
    def direct_answer(state: AgentState):
        msg = deps.chat.invoke(prompts.DIRECT.format(
            memories=_fmt.memories(state.get("memories", [])),
            summary=state.get("summary") or "(none)",
            history=_fmt.history(state["messages"]),
            question=state["question"],
        ))
        return {"answer": msg_text(msg), "grounded": True, "answers_question": True,
                "path": ["direct"]}

    return direct_answer
