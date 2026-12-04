# 06 — FastAPI Backend & Gradio Client UI

## 1. FastAPI Essentials (`src/app/main.py` & `src/app/schemas.py`)

### Lifespan & `app.state`
Never initialize heavy clients (ChromaDB, embeddings, compiled LangGraph) at module import time. Use FastAPI's `@asynccontextmanager async def lifespan(app: FastAPI)` so they are created **once** on server startup and stored on `app.state`:
- `app.state.vectorstore`
- `app.state.graph`
- `app.state.sessions` (tracks valid session UUIDs)

### Schemas as the Public Contract (`schemas.py`)
- Incoming JSON is validated automatically via Pydantic (`ChatRequest`), returning `422 Unprocessable Entity` on bad input.
- Outgoing responses are validated and documented via `response_model=...` (`SessionResponse`, `UploadResponse`, `ChatResponse`).
- FastAPI auto-generates interactive Swagger docs at `http://127.0.0.1:8000/docs`, letting you test every endpoint before building any UI.

### File Uploads & Error Handling
- Accepting PDFs uses `file: UploadFile` (requires the `python-multipart` package).
- Read bytes asynchronously with `pdf_bytes = await file.read()`, then offload parsing/indexing with `await asyncio.to_thread(...)`.
- Translate domain errors into clean HTTP status codes using `HTTPException`:
  - Unknown `session_id` → `404 Not Found`
  - Non-PDF file or scanned PDF with no extractable text (`ValueError`) → `400 Bad Request`

---

## 2. Gradio Client UI (`ui/gradio_app.py`)

### True Client-Server Separation
`ui/gradio_app.py` does **not** import anything from `src/app/`. It communicates with FastAPI purely over HTTP via `httpx.Client(base_url="http://127.0.0.1:8000")`. That mirrors how any real web or mobile frontend consumes a backend API.

### Key Gradio 6 Patterns
- **Per-tab state (`gr.State`)**: Holds `session_id` independently for each browser tab.
- **Auto-initialization (`demo.load`)**: Calls `POST /sessions` automatically when the page opens, and a **New Session** button calls the same function to start fresh (new `session_id`, cleared chat, isolated PDFs).
- **Messages format (`gr.Chatbot`)**: Modern Gradio expects OpenAI-style message dicts (`{"role": "user", "content": "..."}` and `{"role": "assistant", "content": "..."}`).
- **Event wiring**: `.upload()`, `.click()`, and `.submit()` connect UI components to plain Python functions (`inputs -> outputs`). Returning `""` for the textbox clears it after sending.
- **Live RAG Inspector**: Rendering `used_rag`, `expanded_queries`, and `sources` in a side `gr.Markdown` panel makes the invisible LangGraph + Decisions API pipeline observable in real time.

---

## 3. Running Both Services Locally
```powershell
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000, Swagger at /docs)
uv run uvicorn app.main:app --reload

# Terminal 2 — Gradio demo UI (http://127.0.0.1:7860)
uv run python ui/gradio_app.py
```
