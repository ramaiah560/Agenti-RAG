"""Box 5 - Relevance grader: LLM grades each chunk (batched, parallel); drops irrelevant."""
from agentic_rag.graph import prompts
from agentic_rag.graph.deps import Deps
from agentic_rag.graph.schemas import ChunkGrade
from agentic_rag.graph.state import AgentState
from agentic_rag.llm import structured


def make(deps: Deps):
    llm = structured(deps.judge, ChunkGrade)

    def grader(state: AgentState):
        chunks = state.get("candidates", [])
        q = state["standalone_question"]
        grades = llm.batch(
            [prompts.GRADER.format(question=q, chunk=c.text[:3000]) for c in chunks],
            config={"max_concurrency": 4},
        ) if chunks else []
        relevant = [c for c, g in zip(chunks, grades) if g.relevant]
        update = {"relevant": relevant, "path": [f"grade:{len(relevant)}/{len(chunks)}"]}
        if not relevant:
            update["rewrite_feedback"] = (
                f"0 of {len(chunks)} retrieved chunks were relevant to: {q}")
        return update

    return grader
