from fakes import chunk

from agentic_rag.config import Settings
from agentic_rag.graph.edges import after_router, make_after_grade, make_after_grounding

S = Settings(_env_file=None)
grade, ground = make_after_grade(S), make_after_grounding(S)


def test_router_edges():
    assert after_router({"route": "vectorstore"}) == "rewrite"
    assert after_router({"route": "web_search"}) == "web_search"
    assert after_router({"route": "direct"}) == "direct_answer"


def test_grade_edges():
    assert grade({"relevant": [chunk(1)]}) == "build_context"
    assert grade({"relevant": [], "retrieval_attempts": 1}) == "rewrite"
    assert grade({"relevant": [], "retrieval_attempts": 3}) == "web_search"
    assert grade({"relevant": [], "retrieval_attempts": 3,
                  "web_fallback_used": True}) == "build_context"


def test_grounding_edges():
    assert ground({"grounded": True, "answers_question": True}) == "respond"
    assert ground({"grounded": False, "generation_attempts": 1}) == "generate"
    assert ground({"grounded": False, "generation_attempts": 3}) == "respond"
    assert ground({"grounded": True, "answers_question": False, "route": "vectorstore",
                   "retrieval_attempts": 1}) == "rewrite"
    assert ground({"grounded": True, "answers_question": False, "route": "vectorstore",
                   "retrieval_attempts": 3}) == "respond"
