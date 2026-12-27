"""Pydantic v2 schemas for the HOSE AI Research Assistant REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    service: str = "hose-ai-api"
    llm_provider: str
    vector_store: str = "pgvector"


class ChatTurn(BaseModel):
    """A single prior conversation turn."""

    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    """Incoming user question for the HOSE AI Agent."""

    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    history: list[ChatTurn] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    """Serialized audit trace of a tool call made by the Agent."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""


class ChatResponse(BaseModel):
    """Structured AI Agent answer with tool traces and RAG citations."""

    session_id: str
    answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    latency_ms: float
    provider: str


class TextIngestRequest(BaseModel):
    """JSON payload to ingest a text or Markdown financial document into pgvector."""

    title: str = Field(min_length=2, max_length=255)
    source: str = Field(min_length=2, max_length=255)
    content: str = Field(min_length=10)
    symbol: str | None = Field(default=None, max_length=20)
    period: str | None = Field(default=None, max_length=32)


class IngestResponse(BaseModel):
    """Response summarizing a completed RAG document ingestion."""

    doc_id: str
    source: str
    symbol: str | None = None
    chunks_indexed: int


class DocumentSummary(BaseModel):
    """Metadata of an indexed document in pgvector."""

    doc_id: str
    symbol: str | None = None
    title: str
    source: str
    period: str | None = None
    chunk_count: int
    updated_at: str | None = None
