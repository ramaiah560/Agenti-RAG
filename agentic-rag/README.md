# Agentic RAG

A self-correcting Retrieval-Augmented Generation (RAG) system built on **LangGraph** and **FastAPI** with hybrid search and persistent cross-session memory.

## Key Features

- **Intelligent Query Routing**: Routes each query to the vector knowledge base, Tavily web search fallback, or direct response.
- **Hybrid Retrieval + Reranking**: Combines dense embeddings (`BAAI/bge-small-en-v1.5`) and sparse lexical search (`BM25`) with Reciprocal Rank Fusion (Pinecone or Qdrant) and ONNX cross-encoder reranking (`BAAI/bge-reranker-v2-m3`).
- **Self-Correction Loops**: Grades retrieved chunks for relevance (rewriting via multi-query / HyDE on weak results, up to `max_rewrites`) and checks generated answers for factual grounding before responding.
- **Persistent Short- & Long-Term Memory**: Thread checkpoints (`PostgresSaver`) with automatic conversation summarization plus semantic user-preference memory (`PostgresStore` + `pgvector`).
- **Resilient LLM Tiering**: Uses Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`) with automatic fallback to Google Gemini (`gemini-3.5-flash` / `gemini-3.5-flash-lite`) and LangSmith tracing.
- **Document Ingestion & API/UI**: Incremental SHA-256 manifest ingestion via Docling (`PDF`, `DOCX`, `HTML`, `MD`, `TXT`), REST API (`/chat`, `/documents/upload`, `/ingest`, `/health`, `/users/{id}/memories`), and a built-in web UI.

## Project layout

```
src/agentic_rag/
├── config.py                 # settings & .env loading
├── llm.py                    # Groq primary + automatic Gemini fallback & msg_text()
├── ingestion/
│   ├── parser.py             # Docling (primary) + lightweight DOCX/HTML/MD/TXT fallback
│   ├── chunker.py            # HybridChunker by headings, 300-800 tok, overlap, metadata
│   ├── embedder.py           # local BGE (fastembed) + sparse BM25
│   ├── indexer.py            # Pinecone hybrid serverless or Qdrant dense+BM25 indexer
│   ├── manifest.py           # content-hash plan: new / changed / deleted / unchanged
│   └── pipeline.py           # shared incremental ingestion + CLI: rag-ingest
├── retrieval/
│   ├── hybrid.py             # Pinecone / Qdrant RRF hybrid search; multi-query; HyDE
│   ├── reranker.py           # fastembed ONNX cross-encoder (BGE) | Cohere rerank -> top 5
│   └── web_search.py         # Tavily web fallback
├── graph/
│   ├── state.py              # AgentState: persistent (messages, summary) vs per-turn scratch
│   ├── schemas.py            # Pydantic structured outputs for every LLM decision
│   ├── prompts.py
│   ├── deps.py               # dependency injection
│   ├── edges.py              # pure routing functions
│   ├── builder.py            # StateGraph wiring + compile(checkpointer, store)
│   └── nodes/                # recall, router, rewriter, retrieve, grader, generate, grounding, finalize
├── memory/
│   ├── persistence.py        # PostgresSaver + PostgresStore (pgvector), or "memory" mode
│   └── long_term.py          # recall / remember with dedup; namespace ("memories", user_id)
├── observability/cost.py     # latency, tokens, $/query via usage-metadata callback
└── api/
    ├── server.py             # FastAPI: /, /health, /chat, /documents, /documents/upload, /ingest, /users/{id}/memories
    └── static/index.html     # built-in Web UI
tests/                        # offline tests (no API keys or running DBs required)
```

## Run it

### 1. Configure `.env`

Copy `.env.example` to `.env` and fill in your **Groq** (`GROQ_API_KEY`), **Pinecone** (`PINECONE_API_KEY`), optional **Gemini** fallback (`GEMINI_API_KEY`), optional **LangSmith** (`LANGSMITH_API_KEY`), and **PostgreSQL** (`POSTGRES_URI`).

### 2a. Run with PostgreSQL (recommended)

```bash
docker compose up -d postgres
uv pip install -e ".[dev]"       # or: pip install -r requirements.txt

# Ingest files placed in data/raw/
rag-ingest data/raw

# Start API + Web UI at http://localhost:8001
rag-serve
```

Or run the API + Postgres together in Docker:

```bash
docker compose up --build
```

### 2b. Zero-DB local run (without PostgreSQL running)

Set `POSTGRES_URI=memory` in `.env` (uses LangGraph `InMemorySaver` + `InMemoryStore` while still persisting documents to Pinecone), then run:

```bash
rag-serve
```

Open `http://localhost:8001` for the Web UI, or `http://localhost:8001/docs` for Swagger API docs.

### Headless / API Usage

```bash
curl -s http://localhost:8001/health
curl -s -X POST http://localhost:8001/chat \
  -H "content-type: application/json" \
  -d '{"user_id":"alice","message":"What is in my documents?"}'
```

### Tests

```bash
pytest
```
