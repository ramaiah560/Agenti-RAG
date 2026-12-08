"""Respond -> Box 9 Memory writer -> thread summarizer."""
from langchain_core.messages import AIMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from agentic_rag.graph import prompts
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.nodes import _fmt
from agentic_rag.graph.schemas import MemoryExtraction
from agentic_rag.graph.state import AgentState
from agentic_rag.llm import msg_text, structured
from agentic_rag.memory.long_term import remember


def make_respond(deps: Deps):
    def respond(state: AgentState):
        answer = state["answer"]
        if state.get("route") != "direct" and not state.get("grounded"):
            answer += ("\n\n_Note: parts of this answer could not be fully verified "
                       "against the sources._")
        sources = [{"n": i, "label": c.citation_label(), "origin": c.origin}
                   for i, c in enumerate(state.get("relevant", []), 1)]
        return {"answer": answer,
                "messages": [AIMessage(answer, additional_kwargs={"sources": sources})],
                "path": ["respond"]}

    return respond


def make_memory_writer(deps: Deps):
    llm = structured(deps.judge, MemoryExtraction)

    def memory_writer(state: AgentState, config: RunnableConfig, *, store: BaseStore | None = None):
        uid = _fmt.user_id(config)
        if store is None or not uid:
            return {"path": ["memory:skip"]}
        out: MemoryExtraction = llm.invoke(prompts.MEMORY_EXTRACT.format(
            existing=_fmt.memories(state.get("memories", [])),
            question=state["question"], answer=state["answer"]))
        for m in out.memories:
            remember(store, uid, m.text, m.kind)
        return {"path": [f"memory:+{len(out.memories)}"]}

    return memory_writer


def make_summarizer(deps: Deps):
    s = deps.settings

    def summarize(state: AgentState):
        msgs = state["messages"]
        if len(msgs) <= s.summarize_after_messages:
            return {"path": ["summary:skip"]}
        old = msgs[:-s.keep_last_messages]
        summary = msg_text(deps.judge.invoke(prompts.SUMMARIZE.format(
            summary=state.get("summary") or "(none)",
            messages="\n".join(f"{m.type}: {m.content}" for m in old))))
        return {"summary": summary,
                "messages": [RemoveMessage(id=m.id) for m in old if m.id],
                "path": [f"summary:-{len(old)}"]}

    return summarize
