"""Central settings for ingestion, retrieval, graph execution, and memory."""
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDERS = {"", "tvly-...", "gsk-...", "pcsk-...", "AIza..."}


def has_env_key(name: str) -> bool:
    val = os.getenv(name, "").strip()
    return bool(val) and val not in _PLACEHOLDERS


def _sync_env() -> None:
    load_dotenv(override=False)
    if has_env_key("GEMINI_API_KEY") and not has_env_key("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"].strip()


_sync_env()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLMs (Groq primary, Gemini automatic fallback)
    chat_model: str = "groq:openai/gpt-oss-120b"
    grader_model: str = "groq:openai/gpt-oss-20b"
    fallback_chat_model: str = "google_genai:gemini-3.5-flash"
    fallback_grader_model: str = "google_genai:gemini-3.5-flash-lite"
    chat_max_tokens: int = 600

    # Embeddings (local fastembed BGE + BM25)
    bge_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"

    # Reranking
    rerank_provider: Literal["bge", "cohere"] = "bge"
    bge_reranker: str = "BAAI/bge-reranker-v2-m3"
    cohere_rerank_model: str = "rerank-v3.5"

    # Vector store ("pinecone" | "qdrant")
    vector_store: Literal["pinecone", "qdrant"] = "pinecone"
    pinecone_index: str = "agentic-rag"
    pinecone_namespace: str = "docs"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

        # Infra
    port: int = 8001
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "docs"
    postgres_uri: str = "postgresql://rag:rag@localhost:5433/rag"
    data_dir: str = "data/raw"
    manifest_path: str = "data/ingest_manifest.json"

    # Ingestion
    chunk_min_tokens: int = 300
    chunk_max_tokens: int = 800
    chunk_overlap_tokens: int = 60

    # Retrieval
    retrieve_k: int = 20       # hybrid candidates (after RRF fusion)
    rerank_top_n: int = 5      # passed to grader
    multi_query_n: int = 3

    # Agent loop caps
    max_rewrites: int = 2
    max_regenerations: int = 2

    # Memory
    memory_recall_k: int = 5
    summarize_after_messages: int = 20   # summarize thread when longer than this
    keep_last_messages: int = 6          # messages kept verbatim after summarizing

    def raw_dir(self) -> Path:
        return Path(self.data_dir)


@lru_cache
def get_settings() -> Settings:
    _sync_env()
    return Settings()
