"""FastAPI application exposing HOSE AI Agent, RAG pgvector ingestion, and stock briefs."""

from __future__ import annotations

import json
import uuid
from typing import Any

import structlog
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from ai.agent.graph import HOSEAgent, StockAIBrief
from ai.rag.ingest import RAGIngestionPipeline
from ai.rag.vector_store import PgVectorStore
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentSummary,
    HealthResponse,
    IngestResponse,
    TextIngestRequest,
    ToolCallRecord,
)
from config.settings import settings

logger = structlog.get_logger(__name__)


def _persist_chat_turn(
    store: PgVectorStore,
    *,
    session_id: str,
    question: str,
    response: ChatResponse,
) -> None:
    """Best-effort persistence of user/assistant turns into chat_history."""
    stmt = text("""
        INSERT INTO chat_history (session_id, role, content, tool_calls, citations, latency_ms)
        VALUES (:session_id, :role, :content, CAST(:tool_calls AS jsonb), CAST(:citations AS jsonb), :latency_ms)
        """)
    try:
        with store.engine.begin() as conn:
            conn.execute(
                stmt,
                [
                    {
                        "session_id": session_id,
                        "role": "user",
                        "content": question,
                        "tool_calls": "[]",
                        "citations": "[]",
                        "latency_ms": None,
                    },
                    {
                        "session_id": session_id,
                        "role": "assistant",
                        "content": response.answer,
                        "tool_calls": json.dumps(
                            [t.model_dump() for t in response.tool_calls],
                            ensure_ascii=False,
                        ),
                        "citations": json.dumps(response.citations, ensure_ascii=False),
                        "latency_ms": response.latency_ms,
                    },
                ],
            )
    except Exception as exc:
        logger.debug("chat_history_persist_skipped", error=str(exc))


def create_app(
    *,
    agent: HOSEAgent | None = None,
    ingestion: RAGIngestionPipeline | None = None,
    vector_store: PgVectorStore | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application with injectable AI dependencies."""
    app = FastAPI(
        title="HOSE Stock AI Research Assistant API",
        version="2.0.0",
        description=(
            "RESTful API tích hợp LangGraph AI Agent, Tool Calling trên PostgreSQL Gold Layer "
            "và Hybrid RAG với pgvector cho thị trường chứng khoán HOSE."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Lazy-initialized shared components when not injected (e.g. production runtime)
    state: dict[str, Any] = {
        "agent": agent,
        "ingestion": ingestion,
        "store": vector_store,
    }

    def get_store() -> PgVectorStore:
        if state["store"] is None:
            state["store"] = PgVectorStore()
        return state["store"]

    def get_ingestion() -> RAGIngestionPipeline:
        if state["ingestion"] is None:
            state["ingestion"] = RAGIngestionPipeline(store=get_store())
        return state["ingestion"]

    def get_agent() -> HOSEAgent:
        if state["agent"] is None:
            state["agent"] = HOSEAgent()
        return state["agent"]

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(llm_provider=settings.llm_provider)

    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["agent"])
    def chat(payload: ChatRequest) -> ChatResponse:
        session_id = payload.session_id or uuid.uuid4().hex[:16]
        history = [turn.model_dump() for turn in payload.history]
        result = get_agent().ask(payload.question, session_history=history)

        response = ChatResponse(
            session_id=session_id,
            answer=result.answer,
            tool_calls=[
                ToolCallRecord(name=t.name, args=t.args, summary=t.summary)
                for t in result.tool_calls
            ],
            citations=result.citations,
            latency_ms=result.latency_ms,
            provider=result.provider,
        )
        if state["store"] is not None:
            _persist_chat_turn(
                get_store(),
                session_id=session_id,
                question=payload.question,
                response=response,
            )
        return response

    @app.post("/api/v1/documents/ingest", response_model=IngestResponse, tags=["rag"])
    def ingest_text_document(payload: TextIngestRequest) -> IngestResponse:
        res = get_ingestion().ingest_text(
            payload.content,
            title=payload.title,
            source=payload.source,
            symbol=payload.symbol,
            period=payload.period,
        )
        return IngestResponse(
            doc_id=res.doc_id,
            source=res.source,
            symbol=res.symbol,
            chunks_indexed=res.chunks_indexed,
        )

    @app.post("/api/v1/documents/upload", response_model=IngestResponse, tags=["rag"])
    async def upload_document(
        file: UploadFile = File(...),
        symbol: str | None = Form(default=None),
        period: str | None = Form(default=None),
        title: str | None = Form(default=None),
    ) -> IngestResponse:
        filename = file.filename or "uploaded_document.txt"
        lower_name = filename.lower()
        if not lower_name.endswith((".pdf", ".md", ".txt")):
            raise HTTPException(
                status_code=400,
                detail="Chỉ hỗ trợ định dạng .pdf, .md hoặc .txt",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Tệp tải lên rỗng.")

        resolved_title = title or filename.rsplit(".", 1)[0]
        if lower_name.endswith(".pdf"):
            res = get_ingestion().ingest_pdf_bytes(
                raw_bytes,
                title=resolved_title,
                source=filename,
                symbol=symbol,
                period=period,
            )
        else:
            res = get_ingestion().ingest_text(
                raw_bytes.decode("utf-8", errors="ignore"),
                title=resolved_title,
                source=filename,
                symbol=symbol,
                period=period,
            )

        return IngestResponse(
            doc_id=res.doc_id,
            source=res.source,
            symbol=res.symbol,
            chunks_indexed=res.chunks_indexed,
        )

    @app.get("/api/v1/documents", response_model=list[DocumentSummary], tags=["rag"])
    def list_documents() -> list[DocumentSummary]:
        docs = get_store().list_documents()
        return [DocumentSummary(**doc) for doc in docs]

    @app.delete("/api/v1/documents/{doc_id}", tags=["rag"])
    def delete_document(doc_id: str) -> dict[str, Any]:
        deleted = get_store().delete_document(doc_id)
        if deleted == 0:
            raise HTTPException(
                status_code=404, detail=f"Không tìm thấy document '{doc_id}'"
            )
        return {"doc_id": doc_id, "deleted_chunks": deleted}

    @app.get(
        "/api/v1/stocks/{symbol}/ai-brief", response_model=StockAIBrief, tags=["agent"]
    )
    def get_stock_ai_brief(symbol: str) -> StockAIBrief:
        return get_agent().generate_stock_brief(symbol=symbol)

    return app


app = create_app()
