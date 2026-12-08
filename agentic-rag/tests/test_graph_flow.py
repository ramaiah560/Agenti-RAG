from fakes import make_deps
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agentic_rag.graph.builder import build_graph
from agentic_rag.graph.schemas import ExtractedMemory


def run(graph, text, thread="t1", user="u1"):
    return graph.invoke({"messages": [HumanMessage(text)]},
                        {"configurable": {"thread_id": thread, "user_id": user},
                         "recursion_limit": 50})


def turn_path(out):
    p = out["path"]
    last = max(i for i, x in enumerate(p) if x == "recall")
    return p[last:]


def test_happy_path_single_pass():
    deps, _judge = make_deps()
    out = run(build_graph(deps), "What is X?")
    path = turn_path(out)
    assert path[:6] == ["recall", "router:vectorstore", "rewrite:multi_query",
                        "retrieve:20->5", "grade:5/5", "context:5"]
    assert "generate#1" in path and "ground:ok/ans" in path
    assert "generate#2" not in path
    assert out["answer"].startswith("answer v1")


def test_loop1_rewrites_capped_then_web_fallback():
    # Nothing from the vectorstore is ever relevant; web chunks are.
    deps, _judge = make_deps(relevant=lambda prompt, n: "chunk 10" in prompt)  # web chunks are 100, 101
    out = run(build_graph(deps), "obscure question")
    path = turn_path(out)
    assert sum(p.startswith("rewrite") for p in path) == 1 + deps.settings.max_rewrites
    assert "web:2" in path and out["web_fallback_used"]
    assert path[path.index("web:2") + 1] == "grade:2/2"
    assert path[-3:] == ["respond", "memory:skip", "summary:skip"]


def test_loop2_regenerates_capped_then_ships_with_caveat():
    deps, _ = make_deps(grounded=lambda n: (False, True))
    out = run(build_graph(deps), "Q")
    path = turn_path(out)
    gens = [p for p in path if p.startswith("generate#")]
    assert gens == [f"generate#{i}" for i in range(1, 2 + deps.settings.max_regenerations)]
    assert "could not be fully verified" in out["answer"]


def test_regeneration_succeeds_on_second_try():
    deps, _ = make_deps(grounded=lambda n: (n >= 2, True))
    out = run(build_graph(deps), "Q")
    assert [p for p in turn_path(out) if p.startswith("generate#")] == ["generate#1",
                                                                        "generate#2"]
    assert "could not be fully verified" not in out["answer"]


def test_direct_route_skips_retrieval():
    deps, _judge = make_deps(route="direct")
    out = run(build_graph(deps), "hi!")
    path = turn_path(out)
    assert path[:3] == ["recall", "router:direct", "direct"]
    assert not any(p.startswith(("retrieve", "grade", "ground")) for p in path)


def test_short_term_memory_resumes_thread():
    deps, _ = make_deps()
    g = build_graph(deps, checkpointer=InMemorySaver())
    run(g, "first", thread="A")
    out = run(g, "second", thread="A")
    assert [m.type for m in out["messages"]] == ["human", "ai", "human", "ai"]
    other = run(g, "fresh", thread="B")
    assert len(other["messages"]) == 2


def test_long_term_memory_crosses_threads_per_user():
    deps, _ = make_deps(memories=[ExtractedMemory(text="User prefers bullet points",
                                                  kind="preference")])
    store = InMemoryStore()
    g = build_graph(deps, checkpointer=InMemorySaver(), store=store)
    run(g, "I like bullets", thread="A", user="alice")
    out = run(g, "new question", thread="B", user="alice")
    assert "User prefers bullet points" in out["memories"]
    bob = run(g, "hello", thread="C", user="bob")
    assert bob["memories"] == []


def test_summarizer_trims_long_threads():
    deps, _ = make_deps(route="direct")
    deps.settings.summarize_after_messages = 6
    deps.settings.keep_last_messages = 2
    g = build_graph(deps, checkpointer=InMemorySaver())
    for i in range(4):
        out = run(g, f"msg {i}", thread="long")
    assert out["summary"] == "summary of earlier turns"
    assert len(out["messages"]) <= 6
