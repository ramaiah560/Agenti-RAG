"""FastAPI service + Web UI for Agentic RAG.

Endpoints:
  GET  /                         Web UI
  GET  /health                   Readiness and missing configuration check
  POST /chat                     Run Agentic RAG turn {user_id, thread_id?, message}
  GET  /documents                List documents in data/raw and index status
  POST /documents/upload         Upload documents and run incremental ingestion
  POST /ingest                   Run incremental (or full) ingestion on data/raw
  GET  /users/{user_id}/memories List user's long-term memories
  DELETE /users/{user_id}/memories/{key}
"""
from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from agentic_rag.config import get_settings, has_env_key
from agentic_rag.graph.builder import build_graph
from agentic_rag.ingestion.indexer import get_pinecone, get_qdrant
from agentic_rag.ingestion.manifest import Manifest
from agentic_rag.ingestion.parser import SUPPORTED
from agentic_rag.ingestion.pipeline import discover, ingest_directory
from agentic_rag.memory.long_term import ns
from agentic_rag.memory.persistence import postgres_persistence
from agentic_rag.observability.cost import track

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
STATE: dict = {}


def _has_gemini() -> bool:
    return has_env_key("GEMINI_API_KEY") or has_env_key("GOOGLE_API_KEY")


def _missing_keys() -> list[str]:
    s = get_settings()
    missing: list[str] = []
    needs_groq = s.chat_model.startswith("groq:") or s.grader_model.startswith("groq:")
    if needs_groq and not has_env_key("GROQ_API_KEY") and not _has_gemini():
        missing.append("Set GROQ_API_KEY or GEMINI_API_KEY in .env")
    if s.vector_store == "pinecone" and not has_env_key("PINECONE_API_KEY"):
        missing.append("Set PINECONE_API_KEY in .env")
    if s.rerank_provider == "cohere" and not has_env_key("COHERE_API_KEY"):
        missing.append("Set COHERE_API_KEY in .env (or use RERANK_PROVIDER=bge)")
    return missing


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.clear()
    with ExitStack() as stack:
        try:
            checkpointer, store = stack.enter_context(postgres_persistence())
            STATE["checkpointer"] = checkpointer
            STATE["store"] = store
            STATE["persistence_ok"] = True
        except Exception as exc:  # noqa: BLE001
            log.warning("Persistence unavailable on startup: %s", exc)
            STATE["persistence_ok"] = False
            STATE["persistence_error"] = str(exc)

        missing = _missing_keys()
        if missing:
            log.warning("Graph deferred at startup: %s", "; ".join(missing))
            STATE["startup_error"] = "; ".join(missing)
        elif STATE.get("persistence_ok"):
            try:
                STATE["graph"] = build_graph(
                    checkpointer=STATE["checkpointer"], store=STATE["store"]
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("Failed to build graph on startup: %s", exc)
                STATE["startup_error"] = str(exc)
        yield


app = FastAPI(title="Agentic RAG", lifespan=lifespan)


class ChatIn(BaseModel):
    user_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    thread_id: str | None = None


class ChatOut(BaseModel):
    thread_id: str
    answer: str
    sources: list[dict]
    path: list[str]
    latency_s: float
    cost_usd: float


def _vector_store_status() -> tuple[bool, int, str | None]:
    s = get_settings()
    try:
        if s.vector_store == "pinecone":
            pc = get_pinecone()
            if not pc.has_index(s.pinecone_index):
                return True, 0, None
            stats = pc.Index(s.pinecone_index).describe_index_stats()
            ns_stats = (stats.namespaces or {}).get(s.pinecone_namespace)
            count = int(ns_stats.vector_count) if ns_stats else 0
            return True, count, None
        client = get_qdrant()
        if not client.collection_exists(s.qdrant_collection):
            return True, 0, None
        info = client.get_collection(s.qdrant_collection)
        return True, int(info.points_count or 0), None
    except Exception as exc:  # noqa: BLE001
        return False, 0, str(exc)


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    s = get_settings()
    vs_ok, chunks, vs_err = await run_in_threadpool(_vector_store_status)
    missing = _missing_keys()
    persistence_ok = bool(STATE.get("persistence_ok"))
    if not persistence_ok:
        missing.append(
            f"Start Postgres/pgvector or set POSTGRES_URI=memory ({STATE.get('persistence_error', 'unavailable')})"
        )
    if not vs_ok:
        missing.append(f"{s.vector_store} unavailable ({vs_err or 'connection error'})")
    return {
        "status": "ok" if not missing else "degraded",
        "ready": not missing and STATE.get("graph") is not None,
        "llm_configured": not any("GROQ" in m or "GEMINI" in m for m in _missing_keys()),
        "gemini_fallback": _has_gemini(),
        "tavily_configured": has_env_key("TAVILY_API_KEY"),
        "cohere_configured": has_env_key("COHERE_API_KEY"),
        "langsmith_tracing": has_env_key("LANGSMITH_API_KEY"),
        "vector_store": s.vector_store,
        "vector_store_ok": vs_ok,
        "collection": s.pinecone_index if s.vector_store == "pinecone" else s.qdrant_collection,
        "indexed_chunks": chunks,
        "memory_mode": "memory" if s.postgres_uri.strip().lower() == "memory" else "postgres",
        "persistence_ok": persistence_ok,
        "missing_requirements": missing,
    }


def _run(body: ChatIn, thread_id: str) -> ChatOut:
    graph = STATE.get("graph")
    if graph is None:
        detail = STATE.get("startup_error") or STATE.get("persistence_error") or "Graph not initialized."
        raise HTTPException(status_code=503, detail=detail)
    cfg = {
        "configurable": {"thread_id": thread_id, "user_id": body.user_id.strip()},
        "recursion_limit": 40,
    }
    with track() as u:
        out = graph.invoke({"messages": [HumanMessage(body.message.strip())]}, cfg)
        if out.get("web_fallback_used"):
            u.add_flat("tavily_search")
        if get_settings().rerank_provider == "cohere":
            u.add_flat("cohere_rerank", out.get("retrieval_attempts", 0))
    sources = out["messages"][-1].additional_kwargs.get("sources", [])
    # `path` accumulates across turns in the checkpoint; return only this turn's.
    path = out.get("path", [])
    start = max(i for i, p in enumerate(path) if p == "recall") if "recall" in path else 0
    return ChatOut(
        thread_id=thread_id,
        answer=out["answer"],
        sources=sources,
        path=path[start:],
        latency_s=round(u.latency_s, 3),
        cost_usd=round(u.cost_usd, 6),
    )


@app.post("/chat", response_model=ChatOut)
async def chat(body: ChatIn) -> ChatOut:
    if not body.message.strip():
        raise HTTPException(status_code=422, detail="Message cannot be empty.")
    return await run_in_threadpool(_run, body, body.thread_id or str(uuid.uuid4()))


@app.get("/documents")
async def list_documents():
    s = get_settings()
    manifest = Manifest(s.manifest_path)
    files = discover(s.raw_dir())
    return [
        {
            "name": p.name,
            "path": p.as_posix(),
            "size_bytes": p.stat().st_size,
            "indexed": p.as_posix() in manifest.entries,
        }
        for p in files
    ]


@app.post("/documents/upload")
async def upload_documents(files: Annotated[list[UploadFile], File()], ingest: bool = True):
    s = get_settings()
    raw_dir = s.raw_dir()
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for f in files:
        name = Path(f.filename or "").name
        if not name or name in {".", ".."}:
            raise HTTPException(status_code=400, detail="Invalid file name.")
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type for {name}. Supported: {sorted(SUPPORTED)}",
            )
        dest = raw_dir / name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(dest.as_posix())
    summary = await run_in_threadpool(ingest_directory) if ingest else None
    return {"uploaded": saved, "ingestion": summary}


@app.post("/ingest")
async def ingest_endpoint(full: bool = False):
    try:
        return await run_in_threadpool(ingest_directory, None, full)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ingestion failed: {exc}") from exc


@app.get("/users/{user_id}/memories")
async def list_memories(user_id: str):
    store = STATE.get("store")
    if store is None:
        return []
    items = store.search(ns(user_id), limit=100)
    return [{"id": i.key, **i.value} for i in items]


@app.delete("/users/{user_id}/memories/{key}")
async def forget(user_id: str, key: str):
    store = STATE.get("store")
    if store is None:
        raise HTTPException(status_code=503, detail="Memory store is not initialized.")
    store.delete(ns(user_id), key)
    return {"deleted": key}


def main() -> None:
    import uvicorn

    uvicorn.run("agentic_rag.api.server:app", host="0.0.0.0", port=get_settings().port)
