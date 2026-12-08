# Agentic RAG

A self-correcting Retrieval-Augmented Generation (RAG) system built on **LangGraph** and **FastAPI** with hybrid dense + sparse retrieval, relevance grading, factual grounding checks, persistent cross-session memory, and automatic **Groq → Gemini** LLM fallback.

## Architecture

```mermaid
flowchart LR
  subgraph INGEST["1 · Ingestion"]
    A[PDF / DOCX / HTML / MD / TXT] --> B[Docling + Fallback Parser]
    B --> C[Structural Chunker<br/>300-800 tok + overlap]
    C --> D[Local BGE + BM25<br/>fastembed]
    D --> E[(Pinecone / Qdrant)]
    M[[SHA-256 Manifest]] -.incremental.-> B
  end

  subgraph AGENT["2 · Query Pipeline (LangGraph)"]
    R0[recall] --> R1{router}
    R1 -- vectorstore --> RW[rewriter<br/>multi-query / HyDE]
    R1 -- web_search --> W[Tavily]
    R1 -- direct --> DA[direct_answer]
    RW --> HR[hybrid search + BGE rerank]
    HR --> G{grader}
    W --> G
    G -- none relevant, tries <= 2 --> RW
    G -- rewrites exhausted --> W
    G -- relevant --> CB[build_context] --> GEN[generate w/ citations]
    GEN --> GC{grounding check}
    GC -- unsupported, tries <= 2 --> GEN
    GC -- grounded, misses Q --> RW
    GC -- ok / budget spent --> RESP[respond]
    DA --> RESP
    RESP --> MW[memory_writer] --> SUM[summarize]
  end

  E --> HR
  subgraph MEM["3 · Memory (PostgreSQL + pgvector)"]
    CP[(PostgresSaver<br/>thread_id)]
    ST[(PostgresStore<br/>user_id namespace)]
  end
  AGENT <--> CP
  R0 <-- search --> ST
  MW -- put --> ST
```

## Key Features

- **Intelligent Query Routing**: Routes each query to the vector knowledge base, Tavily web search fallback, or direct response.
- **Hybrid Retrieval + Reranking**: Combines dense embeddings (`BAAI/bge-small-en-v1.5`) and sparse lexical search (`Qdrant/bm25`) with Reciprocal Rank Fusion (`Pinecone` serverless or `Qdrant`) plus ONNX cross-encoder reranking (`BAAI/bge-reranker-v2-m3`).
- **Self-Correction Loops**: Grades retrieved chunks for relevance (rewriting via multi-query / HyDE up to `MAX_REWRITES=2`) and verifies generated answers against sources before returning (`MAX_REGENERATIONS=2`).
- **Persistent Short- & Long-Term Memory**: Thread checkpoints (`PostgresSaver`) with automatic conversation summarization plus semantic user-preference memory (`PostgresStore` + `pgvector`).
- **Resilient LLM Tiering**: Uses Groq (`groq:openai/gpt-oss-120b` / `groq:openai/gpt-oss-20b`) with automatic fallback to Google Gemini (`google_genai:gemini-3.5-flash` / `gemini-3.5-flash-lite`) and LangSmith tracing.
- **Incremental Ingestion & Built-in Web UI**: SHA-256 manifest skips unchanged files, supports `PDF`, `DOCX`, `HTML`, `MD`, and `TXT`, and serves a dark-mode Web UI + REST API from FastAPI.

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph, LangChain |
| Primary / Fallback LLMs | Groq (`langchain-groq`) → Google Gemini (`langchain-google-genai`) |
| Document Parsing & Chunking | Docling (`HybridChunker`), `python-docx`, `BeautifulSoup`, `tiktoken` |
| Embeddings & Reranker | `fastembed` (`BAAI/bge-small-en-v1.5`, `Qdrant/bm25`, `BAAI/bge-reranker-v2-m3`) or Cohere |
| Vector Database | Pinecone (serverless hybrid) or Qdrant |
| Memory / Persistence | PostgreSQL + `pgvector` (`PostgresSaver`, `PostgresStore`) or `memory` mode |
| API & UI | FastAPI, Uvicorn, vanilla HTML/CSS/JS |
| Observability | LangSmith + per-query token/cost tracker |

## Project Structure

```text
agentic-rag/
├── .env.example              # Environment template
├── Dockerfile                # Container image for the API service
├── docker-compose.yml        # PostgreSQL (pgvector) + optional Qdrant + API
├── pyproject.toml            # Project metadata & dependencies
├── requirements.txt          # Pip-compatible dependency list
├── data/raw/                 # Source documents for CLI ingestion
├── src/agentic_rag/
│   ├── config.py             # Pydantic settings & .env loader
│   ├── llm.py                # Groq primary + automatic Gemini fallback
│   ├── ingestion/            # parser, chunker, embedder, indexer, manifest, pipeline
│   ├── retrieval/            # hybrid search, cross-encoder reranker, Tavily web search
│   ├── graph/                # state, schemas, prompts, deps, edges, builder, nodes/
│   ├── memory/               # PostgresSaver / PostgresStore & semantic user recall
│   ├── observability/        # per-query latency & token/cost accounting
│   └── api/                  # FastAPI server & static/index.html Web UI
└── tests/                    # Offline test suite (no API keys or running DBs required)
```

## Quickstart

```bash
git clone https://github.com/ramaiah560/Agenti-RAG.git
cd Agenti-RAG/agentic-rag
cp .env.example .env
```

Edit `.env` and add your keys (`GROQ_API_KEY`, `PINECONE_API_KEY`, and optional `GEMINI_API_KEY`, `TAVILY_API_KEY`, `LANGSMITH_API_KEY`).

### 1. Install Dependencies

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
# or: pip install -r requirements.txt
```

### 2. Start PostgreSQL (with `pgvector`)

```bash
docker compose up -d postgres
```

*(For quick local runs without Docker/Postgres, set `POSTGRES_URI=memory` in `.env`.)*

### 3. Ingest Documents & Start Server

```bash
# Optional CLI ingestion (you can also upload files directly in the Web UI)
rag-ingest data/raw

# Start FastAPI backend + Web UI on port 8001
rag-serve
```

- **Web UI**: http://localhost:8001
- **Swagger API Docs**: http://localhost:8001/docs

Or start everything with Docker Compose:

```bash
docker compose up --build
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Built-in Web UI |
| `GET` | `/health` | Readiness, vector index count, DB & key status |
| `POST` | `/chat` | Run an Agentic RAG turn (`user_id`, `message`, optional `thread_id`) |
| `GET` | `/documents` | List files in `data/raw` and index status |
| `POST` | `/documents/upload` | Upload documents and trigger incremental ingestion |
| `POST` | `/ingest` | Trigger incremental or full re-ingestion (`?full=true`) |
| `GET` | `/users/{user_id}/memories` | List stored long-term memories for a user |
| `DELETE` | `/users/{user_id}/memories/{key}` | Delete a specific user memory |

### Example Request

```bash
curl -s http://localhost:8001/health
curl -s -X POST http://localhost:8001/chat \
  -H "content-type: application/json" \
  -d '{"user_id":"alice","message":"What is in my documents?"}'
```

## Running Tests

```bash
pytest -v
```
