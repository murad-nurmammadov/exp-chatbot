# exp-chatbot

A minimal, session-scoped RAG chatbot MVP built to learn **FastAPI**, **LangChain**, **LangGraph**, **OpenAI Decisions API**, and **ChromaDB**, paired with a thin Gradio demo UI.

## Stack
- **API**: FastAPI + Pydantic (`src/app/main.py`, `src/app/schemas.py`)
- **Orchestration & Memory**: LangGraph (`StateGraph` + `InMemorySaver`)
- **Generation & Query Expansion**: Anthropic (`langchain-anthropic`)
- **Routing & Reranking**: OpenAI Decisions API (`langchain_openai.decisions.OpenAIDecisions`)
- **Embeddings & Vector Store**: OpenAI Embeddings + embedded ChromaDB (`./data/chroma`)
- **Demo UI**: Gradio (`ui/gradio_app.py`) calling FastAPI over HTTP (`httpx`)

## Project Structure
```text
exp-chatbot/
├── src/app/          # Backend package (config, schemas, vectorstore, decisions, graph, main)
├── ui/               # Gradio demo client
├── scripts/          # Manual live smoke-test scripts
├── tests/            # Automated pytest suite (planned)
├── learned-lessons/  # Study notes from building each layer
├── data/             # Local ChromaDB storage & sample PDFs (gitignored)
├── .env              # ANTHROPIC_API_KEY, OPENAI_API_KEY (gitignored)
└── pyproject.toml
```

## Quick Start
1. Create `.env` in the project root:
   ```env
   ANTHROPIC_API_KEY=sk-ant-...
   OPENAI_API_KEY=sk-...
   ```
2. Install dependencies:
   ```powershell
   uv sync
   ```
3. Run the FastAPI backend (Swagger UI at `http://127.0.0.1:8000/docs`):
   ```powershell
   uv run uvicorn app.main:app --reload
   ```
4. Run the Gradio UI in a second terminal (`http://127.0.0.1:7860`):
   ```powershell
   uv run python ui/gradio_app.py
   ```

## API Endpoints
- `POST /sessions` — Create a new chat session
- `GET /sessions` — List active sessions (newest first)
- `GET /sessions/{session_id}` — Fetch session metadata & message history
- `POST /sessions/{session_id}/documents` — Upload and index a PDF scoped to the session
- `POST /sessions/{session_id}/chat` — Send a message through the RAG LangGraph

## Planned for Later
- **Full Persistence**: Replace in-memory `app.state.sessions` and `InMemorySaver` with SQLite (`AsyncSqliteSaver` + session metadata table) so sessions survive FastAPI restarts.
- **PDF Deduplication**: Compute SHA-256 (`hashlib`) of uploaded PDF bytes and check Chroma metadata (`file_hash` + `session_id`) before embedding to prevent duplicate chunks in the same session.
- **Session Renaming**: Add `PATCH /sessions/{session_id}` to rename sessions from the UI.
