from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig

from agentic_rag.retrieval.types import RetrievedChunk


def user_id(config: RunnableConfig) -> str:
    return (config.get("configurable") or {}).get("user_id", "")


def history(messages: list[AnyMessage], n: int = 6) -> str:
    # exclude the current user message (last), which is passed separately
    recent = messages[:-1][-n:]
    return "\n".join(f"{m.type}: {m.content}" for m in recent) or "(none)"


def memories(items: list[str]) -> str:
    return "\n".join(f"- {m}" for m in items) or "(nothing yet)"


def context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.citation_label()})\n{c.text}"
                       for i, c in enumerate(chunks, 1)) or "(no sources)"
