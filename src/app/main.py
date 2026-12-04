import asyncio
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, UploadFile
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.decisions import DecisionClient
from app.graph import build_graph
from app.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    SessionDetailResponse,
    SessionResponse,
    SessionSummary,
    SourceChunk,
    UploadResponse,
)
from app.vectorstore import SessionVectorStore


# A singleton is a design pattern that restricts a class to only one single instance
# throughout the entire lifetime of your application, and provides a global point of
# access to that instance.


@asynccontextmanager
async def lifespan(app: FastAPI):
    # initialize shared singletons on app.state
    vectorstore = SessionVectorStore(settings)  # repository pattern ?
    decisions = DecisionClient(settings)  # adapter pattern ?
    graph = build_graph(settings, vectorstore, decisions)

    app.state.vectorstore = vectorstore
    app.state.graph = graph
    app.state.sessions = {}  # session_id -> {"title", "created_at", "files"}

    # anything before yield runs on app startup, anything after it on shutdown
    yield  # the app runs and handles requests while paused here


app = FastAPI(title="RAG Chatbot MVP", lifespan=lifespan)


@app.post("/sessions", response_model=SessionResponse)
async def create_session() -> SessionResponse:
    session_id = str(uuid.uuid4())
    app.state.sessions[session_id] = {
        "title": "New Chat",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": [],
    }
    return SessionResponse(session_id=session_id)


@app.get("/sessions", response_model=list[SessionSummary])
async def list_sessions() -> list[SessionSummary]:
    # Return newest sessions first (dicts preserve insertion order)
    return [
        SessionSummary(
            session_id=sid,
            title=meta["title"],
            created_at=meta["created_at"],
            files=meta["files"],
        )
        for sid, meta in reversed(app.state.sessions.items())
    ]


@app.get("/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_session(session_id: str) -> SessionDetailResponse:
    meta = app.state.sessions.get(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    snapshot = await app.state.graph.aget_state(
        config={"configurable": {"thread_id": session_id}}
    )
    raw_messages = (
        snapshot.values.get("messages", []) if snapshot and snapshot.values else []
    )

    messages: list[ChatMessage] = []
    for msg in raw_messages:
        if isinstance(msg, HumanMessage):
            messages.append(ChatMessage(role="user", content=str(msg.content)))
        elif isinstance(msg, AIMessage):
            messages.append(ChatMessage(role="assistant", content=str(msg.content)))

    return SessionDetailResponse(
        session_id=session_id,
        title=meta["title"],
        files=meta["files"],
        messages=messages,
    )


@app.post("/sessions/{session_id}/documents", response_model=UploadResponse)
async def upload_document(session_id: str, file: UploadFile) -> UploadResponse:
    meta = app.state.sessions.get(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    try:
        chunks_added = await asyncio.to_thread(
            app.state.vectorstore.add_pdf,
            session_id,
            filename,
            pdf_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if filename not in meta["files"]:
        meta["files"].append(filename)

    return UploadResponse(
        session_id=session_id,
        filename=filename,
        chunks_added=chunks_added,
    )


@app.post("/sessions/{session_id}/chat", response_model=ChatResponse)
async def chat(session_id: str, payload: ChatRequest) -> ChatResponse:
    meta = app.state.sessions.get(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    # Auto-title the session from its first user message
    if meta["title"] == "New Chat":
        clean_msg = payload.message.strip()
        meta["title"] = clean_msg[:40] + ("..." if len(clean_msg) > 40 else "")

    result = await app.state.graph.ainvoke(
        {
            "messages": [HumanMessage(content=payload.message)],
            "session_id": session_id,
            # Reset per-turn RAG fields so stale docs don't leak across turns
            "needs_rag": False,
            "expanded_queries": [],
            "retrieved_docs": [],
            "reranked_docs": [],
        },
        config={"configurable": {"thread_id": session_id}},
    )

    sources = [
        SourceChunk(
            filename=str(doc.metadata.get("filename", "")),
            page=int(doc.metadata.get("page", 0)),
            score=round(score, 3),
            snippet=doc.page_content[:200],
        )
        for doc, score in result["reranked_docs"]
    ]

    return ChatResponse(
        session_id=session_id,
        answer=str(result["messages"][-1].content),
        used_rag=result["needs_rag"],
        expanded_queries=result["expanded_queries"],
        sources=sources,
    )
