"""Exact HTTP contracts."""

from typing import Literal

from pydantic import BaseModel, Field


class SessionResponse(BaseModel):
    session_id: str


class SessionSummary(BaseModel):
    session_id: str
    title: str
    created_at: str
    files: list[str]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class SessionDetailResponse(BaseModel):
    session_id: str
    title: str
    files: list[str]
    messages: list[ChatMessage]


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    chunks_added: int


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


class SourceChunk(BaseModel):
    filename: str
    page: int
    score: float
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    used_rag: bool
    expanded_queries: list[str]
    sources: list[SourceChunk]
