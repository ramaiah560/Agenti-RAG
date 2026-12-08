from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from fakes import make_deps
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from qdrant_client import QdrantClient

from agentic_rag.api import server
from agentic_rag.config import Settings, get_settings, has_env_key
from agentic_rag.graph.builder import build_graph
from agentic_rag.graph.schemas import ChunkGrade, ExtractedMemory
from agentic_rag.ingestion.chunker import StructuralChunker
from agentic_rag.ingestion.manifest import Manifest
from agentic_rag.ingestion.parser import DocumentParser
from agentic_rag.llm import FallbackLLM, msg_text, structured
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.retrieval.web_search import web_search


def test_txt_parser_and_chunker(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Refund Policy\n\nEnterprise customers get 30-day refunds.", encoding="utf-8")

    parsed = DocumentParser().parse(doc)
    assert parsed.fallback_text is not None

    chunks = StructuralChunker().chunk(parsed, doc_hash="abc123")
    assert len(chunks) == 1
    assert chunks[0].source == doc.as_posix()
    assert "30-day refunds" in chunks[0].text


def test_manifest_incremental_plan(tmp_path):
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("v1", encoding="utf-8")
    f2.write_text("v1", encoding="utf-8")

    m = Manifest(tmp_path / "manifest.json")
    p1 = m.plan([f1, f2])
    assert len(p1.to_index) == 2
    for path, h in p1.to_index:
        m.record(path.as_posix(), h)
    m.save()

    f1.write_text("v2", encoding="utf-8")
    f2.unlink()
    m2 = Manifest(tmp_path / "manifest.json")
    p2 = m2.plan([f1])
    assert [p.name for p, _ in p2.to_reindex] == ["a.txt"]
    assert p2.to_delete == [f2.as_posix()]


def test_hybrid_missing_collection_returns_empty(monkeypatch):
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.s = Settings(_env_file=None, vector_store="qdrant", qdrant_collection="missing_docs")
    retriever.client = QdrantClient(location=":memory:")
    retriever.embedder = SimpleNamespace()
    assert retriever.search(["refund policy"]) == []

    retriever.s = Settings(_env_file=None, vector_store="pinecone", pinecone_index="missing_idx")
    monkeypatch.setattr(
        "agentic_rag.retrieval.hybrid.get_pinecone",
        lambda: SimpleNamespace(has_index=lambda name: False),
    )
    assert retriever.search(["refund policy"]) == []


def test_web_search_without_api_key_returns_empty(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert not has_env_key("TAVILY_API_KEY")
    assert web_search("latest news") == []

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-...")
    assert web_search("latest news") == []


def test_fastapi_endpoints_and_ui(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"

    s = Settings(
        _env_file=None,
        vector_store="qdrant",
        data_dir=str(raw_dir),
        manifest_path=str(manifest_path),
        qdrant_url=":memory:",
        postgres_uri="memory",
    )
    qdrant = QdrantClient(location=":memory:")
    deps, _ = make_deps(
        memories=[ExtractedMemory(text="User prefers concise answers", kind="preference")]
    )
    store = InMemoryStore()
    checkpointer = InMemorySaver()
    graph = build_graph(deps, checkpointer=checkpointer, store=store)

    @contextmanager
    def fake_persistence():
        yield checkpointer, store

    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.setattr(server, "get_settings", lambda: s)
    monkeypatch.setattr(server, "get_qdrant", lambda: qdrant)
    monkeypatch.setattr(server, "postgres_persistence", fake_persistence)
    monkeypatch.setattr(server, "build_graph", lambda checkpointer=None, store=None: graph)
    monkeypatch.setattr(
        server,
        "ingest_directory",
        lambda root=None, full=False: {
            "new": 1,
            "changed": 0,
            "deleted": 0,
            "unchanged": 0,
            "chunks_indexed": 2,
            "failed": [],
        },
    )
    get_settings.cache_clear()

    with TestClient(server.app) as client:
        # 1. Web UI
        home = client.get("/")
        assert home.status_code == 200
        assert "Agentic RAG" in home.text

        # 2. Health
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["ready"] is True
        assert h.json()["memory_mode"] == "memory"

        # 3. Upload document & list
        up = client.post(
            "/documents/upload",
            files={"files": ("notes.txt", b"Enterprise refunds apply within 30 days.", "text/plain")},
        )
        assert up.status_code == 200
        assert up.json()["ingestion"]["chunks_indexed"] == 2
        docs = client.get("/documents")
        assert docs.status_code == 200
        assert [d["name"] for d in docs.json()] == ["notes.txt"]

        # 4. Chat + persisted memory + delete memory
        chat = client.post("/chat", json={"user_id": "alice", "message": "What is the policy?"})
        assert chat.status_code == 200
        body = chat.json()
        assert body["answer"].startswith("answer v1")
        assert body["path"][0] == "recall"
        assert body["sources"]

        mems = client.get("/users/alice/memories")
        assert mems.status_code == 200
        assert len(mems.json()) == 1
        mem_id = mems.json()[0]["id"]

        deleted = client.delete(f"/users/alice/memories/{mem_id}")
        assert deleted.status_code == 200
        assert client.get("/users/alice/memories").json() == []


def test_llm_fallback_on_primary_failure():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class FailingPrimary(GenericFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("429 quota exceeded")

        def with_structured_output(self, _schema, **_kw):
            return RunnableLambda(lambda _x: (_ for _ in ()).throw(RuntimeError("429")))

    class GeminiBackup(GenericFakeChatModel):
        def with_structured_output(self, _schema, **_kw):
            return RunnableLambda(lambda _x: ChunkGrade(relevant=True))

    fb = FallbackLLM(
        FailingPrimary(messages=iter([])),
        GeminiBackup(messages=iter([AIMessage("short fallback reply")])),
    )
    assert fb.invoke("hi").content == "short fallback reply"
    assert structured(fb, ChunkGrade).invoke("grade").relevant is True
    assert msg_text(AIMessage([{"type": "text", "text": "concise reply", "extras": {}}])) == "concise reply"
