# 02 — Layered Architecture, Patterns, and Incremental Design

## 1. The 4-Layer Architecture

We intentionally separated the application into four clean layers, where each layer only talks to the one directly below it:

```text
Gradio UI (ui/gradio_app.py)
   │  HTTP JSON (httpx)
   ▼
API Contract (src/app/schemas.py)
   │  Pydantic validation
   ▼
HTTP & Orchestration (src/app/main.py  ──▶  src/app/graph.py)
   │  Domain method calls
   ▼
Infrastructure Adapters (src/app/vectorstore.py, src/app/decisions.py, src/app/config.py)
```

| Layer | File(s) | Responsibility |
| :--- | :--- | :--- |
| **Client** | `ui/gradio_app.py` | Pure UI. Knows nothing about Python backend internals, LangGraph, or ChromaDB; only calls HTTP endpoints. |
| **API Contract** | `src/app/schemas.py` | Defines the exact JSON shape entering and leaving FastAPI (`ChatRequest`, `ChatResponse`, `UploadResponse`, etc.). |
| **HTTP & Orchestration** | `src/app/main.py`, `src/app/graph.py` | `main.py` translates HTTP requests/files into calls and maps errors to HTTP status codes (`400`, `404`). `graph.py` owns the RAG workflow and session memory. |
| **Infrastructure Adapters** | `src/app/vectorstore.py`, `src/app/decisions.py`, `src/app/config.py` | Wrap third-party libraries (ChromaDB, `pypdf`, OpenAI Decisions API) behind small, domain-focused classes. |

### Why This Separation Pays Off
- **Swap the UI**: Replace Gradio with React, Next.js, or a CLI without touching a single line of `src/app/`.
- **Swap the DB**: Replace ChromaDB with Qdrant or `pgvector` by editing *only* `vectorstore.py`.
- **Swap the LLM or Reranker**: Change Claude or OpenAI Decisions without changing FastAPI routes.

---

## 2. Repository & Adapter Patterns (`SessionVectorStore` & `DecisionClient`)

Why did we wrap ChromaDB in `SessionVectorStore` and `OpenAIDecisions` in `DecisionClient` instead of calling them directly inside `main.py` and `graph.py`?

1. **Hide complexity behind domain methods**: `main.py` and `graph.py` only call `add_pdf()`, `has_documents()`, `search()`, `should_use_rag()`, and `rerank_documents()`. They never see `PdfReader`, `RecursiveCharacterTextSplitter`, or Chroma `where`/`filter` syntax.
2. **Enforce invariants in one place**: Because `filter={"session_id": session_id}` lives inside `SessionVectorStore.search()`, a LangGraph node can *never* accidentally forget the filter and leak another session's PDFs.
3. **Testability**: In unit tests, you can pass a lightweight fake store or fake decision client into `build_graph(...)` without making real API calls.
4. **No module-level globals**: Wrapping clients in classes makes it easy to instantiate them **once** inside FastAPI's `lifespan` hook (`app.state`) rather than at import time.

---

## 3. Incremental Development (Building Inside-Out)

In real engineering, you rarely write `config.py` and `schemas.py` completely upfront. Instead, build **inside-out** and verify each layer before moving on:

1. **Core data layer (`vectorstore.py`)** → verify with a tiny script (`scripts/test_pipeline.py`) that PDFs index and session isolation works.
2. **Decision helpers (`decisions.py`)** → verify predicate routing and rubric reranking in isolation (`scripts/test_decisions.py`).
3. **Workflow (`graph.py`)** → verify multi-turn memory, routing, expansion, retrieval, and generation (`scripts/test_graph.py`).
4. **HTTP API (`schemas.py` + `main.py`)** → write `schemas.py` right alongside the routes and test via FastAPI's built-in Swagger UI (`/docs`).
5. **Demo UI (`ui/gradio_app.py`)** → connect the frontend last, once the API contract is proven.

Building inside-out means you never have to debug Gradio, FastAPI, LangGraph, and ChromaDB at the same time.
