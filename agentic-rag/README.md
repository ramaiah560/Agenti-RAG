# Agentic RAG

A self-correcting LangGraph agent on top of a hybrid RAG stack. Before answering, it decides **whether** to retrieve, **grades** what it retrieves, **rewrites** weak queries, **checks its own answer for grounding**, and **remembers each user** across sessions.

## Project layout

```
src/agentic_rag/
├── config.py                 # settings & .env loading
├── llm.py                    # chat_llm (generator) + judge_llm (router/grader/grounding)
├── ingestion/
│   ├── parser.py             # Docling (primary) + lightweight DOCX/HTML/MD/TXT fallback
│   ├── chunker.py            # HybridChunker by headings, 300-800 tok, overlap, metadata
│   ├── embedder.py           # dense (bge via fastembed | OpenAI) + sparse BM25
│   ├── indexer.py            # Qdrant collection with named "dense" + "bm25"(IDF) vectors
│   ├── manifest.py           # content-hash plan: new / changed / deleted / unchanged
│   └── pipeline.py           # shared incremental ingestion + CLI: rag-ingest
├── retrieval/
│   ├── hybrid.py             # Qdrant prefetch(dense, bm25) + RRF; multi-query fusion; HyDE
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
    ├── server.py             # FastAPI: /, /health, /chat, /documents, /ingest, /users/{id}/memories
    └── static/index.html     # built-in Web UI
tests/                        # offline tests (no API keys or running DBs required)
```

## Run it

### 1. Configure `.env`

`.env` is pre-configured for **Groq** (`GROQ_API_KEY`), **Pinecone** (`PINECONE_API_KEY`), **LangSmith** (`LANGSMITH_API_KEY`), local BGE embeddings/reranker, and **PostgreSQL** (`POSTGRES_URI`).

### 2a. Run with PostgreSQL (recommended)

```bash
docker compose up -d postgres
.venv\Scripts\activate            # or: uv pip install -e ".[dev]"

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

Open `http://localhost:8001` in your browser to upload documents, chat, inspect the LangGraph execution path, and manage user memories.

### Tests

```bash
pytest
```
