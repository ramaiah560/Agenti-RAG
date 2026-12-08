"""Box 1 - Question + memory: reset per-turn state, recall user facts."""
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from agentic_rag.graph.deps import Deps
from agentic_rag.graph.nodes import _fmt
from agentic_rag.graph.state import AgentState, turn_reset
from agentic_rag.memory.long_term import recall


def make(deps: Deps):
    def recall_node(state: AgentState, config: RunnableConfig, *, store: BaseStore | None = None):
        question = state["messages"][-1].content
        update = turn_reset(question)
        update["memories"] = recall(store, _fmt.user_id(config), question,
                                    deps.settings.memory_recall_k)
        update["path"] = ["recall"]
        return update

    return recall_node
