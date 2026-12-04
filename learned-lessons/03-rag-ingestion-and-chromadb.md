# 03 — RAG Ingestion, Session Scoping, and Embedded ChromaDB

## 1. Embedded ChromaDB (No Docker Required)

ChromaDB runs directly inside your Python process in two embedded modes—neither requires a separate Docker container or server:

- **`chromadb.EphemeralClient()`**: Purely in RAM. Wipes completely when the Python process exits.
- **`chromadb.PersistentClient(path="./data/chroma")`**: Writes vectors and metadata to a local folder so indexed PDFs survive server restarts.

We pass the client into LangChain's `Chroma` wrapper (`langchain_chroma.Chroma`), along with `OpenAIEmbeddings`.

---

## 2. PDF Ingestion Pipeline (`add_pdf`)

1. **Accept raw `bytes` (not file paths)**:
   - FastAPI's `UploadFile` gives you `bytes` via `await file.read()`.
   - Wrapping `pdf_bytes` in `io.BytesIO(pdf_bytes)` creates an in-memory file-like object for `pypdf.PdfReader`, avoiding temporary files on disk and keeping `vectorstore.py` decoupled from FastAPI.
2. **Extract text page-by-page**:
   - Iterating `enumerate(reader.pages, start=1)` preserves the 1-indexed `page` number for citations.
   - Guard against scanned/image-only PDFs: if no pages yield text, raise `ValueError("No extractable text found in PDF.")`, which FastAPI translates into HTTP `400 Bad Request`.
3. **Attach metadata *before* chunking**:
   - Create one `langchain_core.documents.Document` per page with:
     ```python
     metadata={"session_id": session_id, "filename": filename, "page": page_num}
     ```
   - When you call `RecursiveCharacterTextSplitter.split_documents(page_docs)`, every resulting chunk **automatically inherits** its parent page's metadata (`session_id`, `filename`, `page`).

---

## 3. Session Isolation & Persistence Gotcha

To ensure Session A never retrieves Session B's uploaded PDFs:
- Every chunk is tagged with `session_id` at upload time.
- Every search passes `filter={"session_id": session_id}` to `similarity_search(...)`.

### Checking `has_documents(session_id)`
If a session has zero PDFs uploaded, our LangGraph router skips RAG immediately (saving API calls).
- **Pitfall with `PersistentClient`**: Tracking uploaded sessions in an in-memory Python `set` breaks after a server restart (the `set` resets to empty even though `./data/chroma` still has the chunks).
- **Better approach**: Query Chroma directly with `limit=1`:
  ```python
  def has_documents(self, session_id: str) -> bool:
      result = self.store.get(where={"session_id": session_id}, limit=1)
      return len(result["ids"]) > 0
  ```
  This works identically for both `EphemeralClient` and `PersistentClient`.

---

## 4. Don't Block Async Event Loops (`asyncio.to_thread`)

`pypdf.PdfReader`, `RecursiveCharacterTextSplitter`, and `Chroma` are **synchronous** (blocking). Calling them directly inside an `async def` FastAPI endpoint or LangGraph node freezes the entire server's event loop until they finish.

Wrapping synchronous calls with:
```python
await asyncio.to_thread(vectorstore.add_pdf, session_id, filename, pdf_bytes)
await asyncio.to_thread(vectorstore.search, state["session_id"], q, settings.top_k_retrieve)
```
offloads them to a background worker thread so other requests stay responsive.
