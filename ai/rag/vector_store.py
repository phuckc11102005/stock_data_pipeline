"""PostgreSQL + pgvector store with hybrid semantic + keyword search."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import structlog
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from ai.rag.chunker import DocumentChunk
from config.settings import settings

logger = structlog.get_logger(__name__)

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


@dataclass(slots=True)
class RetrievedChunk:
    """A retrieved document chunk with hybrid similarity score."""

    doc_id: str
    symbol: str | None
    title: str
    source: str
    period: str | None
    chunk_index: int
    content: str
    metadata: dict[str, Any]
    score: float
    vector_score: float
    keyword_score: float

    def format_citation(self) -> str:
        """Format a compact, auditable citation label."""
        page = self.metadata.get("page")
        loc = f"trang {page}" if page is not None else f"chunk {self.chunk_index}"
        sym = f"{self.symbol} | " if self.symbol else ""
        return f"[{sym}{self.source}, {loc}]"


def _vector_literal(vec: list[float]) -> str:
    """Serialize a Python float list into pgvector literal syntax '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def _keyword_overlap_score(query: str, content: str) -> float:
    """Compute normalized token overlap between query and chunk text."""
    q_tokens = {t.lower() for t in _TOKEN_RE.findall(query) if len(t) >= 2}
    if not q_tokens:
        return 0.0
    c_tokens = {t.lower() for t in _TOKEN_RE.findall(content)}
    if not c_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


class PgVectorStore:
    """SQLAlchemy repository for pgvector document chunks and hybrid search."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or create_engine(settings.postgres_url, pool_pre_ping=True)

    def ensure_schema(self) -> None:
        """Ensure pgvector extension and document_chunks table exist (idempotent)."""
        dim = settings.embedding_dim
        ddl = f"""
        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE IF NOT EXISTS document_chunks (
            id BIGSERIAL PRIMARY KEY,
            doc_id VARCHAR(128) NOT NULL,
            symbol VARCHAR(20),
            title VARCHAR(255) NOT NULL,
            source VARCHAR(255) NOT NULL,
            period VARCHAR(32),
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            embedding vector({dim}) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            CONSTRAINT uq_document_chunks_doc_idx UNIQUE (doc_id, chunk_index)
        );
        CREATE INDEX IF NOT EXISTS idx_document_chunks_symbol ON document_chunks (symbol);
        CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id ON document_chunks (doc_id);
        """
        with self.engine.begin() as conn:
            conn.execute(text(ddl))

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Idempotently insert or update document chunks and their embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0

        stmt = text(
            """
            INSERT INTO document_chunks (
                doc_id, symbol, title, source, period,
                chunk_index, content, metadata, embedding
            )
            VALUES (
                :doc_id, :symbol, :title, :source, :period,
                :chunk_index, :content, CAST(:metadata AS jsonb), CAST(:embedding AS vector)
            )
            ON CONFLICT (doc_id, chunk_index) DO UPDATE SET
                symbol = EXCLUDED.symbol,
                title = EXCLUDED.title,
                source = EXCLUDED.source,
                period = EXCLUDED.period,
                content = EXCLUDED.content,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding,
                created_at = NOW()
            """
        )

        payload = [
            {
                "doc_id": chunk.doc_id,
                "symbol": chunk.symbol,
                "title": chunk.title,
                "source": chunk.source,
                "period": chunk.period,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "metadata": json.dumps(chunk.metadata, ensure_ascii=False),
                "embedding": _vector_literal(vec),
            }
            for chunk, vec in zip(chunks, embeddings, strict=True)
        ]

        with self.engine.begin() as conn:
            conn.execute(stmt, payload)

        logger.info("pgvector_upsert_complete", count=len(payload))
        return len(payload)

    def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        *,
        symbol: str | None = None,
        top_k: int = 5,
        vector_weight: float = 0.75,
    ) -> list[RetrievedChunk]:
        """Run pgvector cosine similarity search with optional symbol filter and keyword reranking."""
        candidate_limit = max(top_k * 3, 15)
        where_clause = "WHERE UPPER(symbol) = UPPER(:symbol)" if symbol else ""
        sql = text(
            f"""
            SELECT
                doc_id,
                symbol,
                title,
                source,
                period,
                chunk_index,
                content,
                metadata,
                1 - (embedding <=> CAST(:qvec AS vector)) AS vector_score
            FROM document_chunks
            {where_clause}
            ORDER BY embedding <=> CAST(:qvec AS vector) ASC
            LIMIT :candidate_limit
            """
        )
        params: dict[str, Any] = {
            "qvec": _vector_literal(query_embedding),
            "candidate_limit": candidate_limit,
        }
        if symbol:
            params["symbol"] = symbol.strip().upper()

        with self.engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()

        results: list[RetrievedChunk] = []
        kw_weight = 1.0 - vector_weight
        for row in rows:
            vec_score = max(0.0, float(row["vector_score"] or 0.0))
            kw_score = _keyword_overlap_score(query, str(row["content"]))
            combined = vector_weight * vec_score + kw_weight * kw_score
            raw_meta = row["metadata"]
            meta = raw_meta if isinstance(raw_meta, dict) else json.loads(raw_meta or "{}")
            results.append(
                RetrievedChunk(
                    doc_id=str(row["doc_id"]),
                    symbol=row["symbol"],
                    title=str(row["title"]),
                    source=str(row["source"]),
                    period=row["period"],
                    chunk_index=int(row["chunk_index"]),
                    content=str(row["content"]),
                    metadata=meta,
                    score=round(combined, 4),
                    vector_score=round(vec_score, 4),
                    keyword_score=round(kw_score, 4),
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def list_documents(self) -> list[dict[str, Any]]:
        """List all indexed documents with chunk counts."""
        sql = text(
            """
            SELECT
                doc_id,
                symbol,
                title,
                source,
                period,
                COUNT(*) AS chunk_count,
                MAX(created_at) AS updated_at
            FROM document_chunks
            GROUP BY doc_id, symbol, title, source, period
            ORDER BY MAX(created_at) DESC
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(sql).mappings().all()
        return [
            {
                "doc_id": str(r["doc_id"]),
                "symbol": r["symbol"],
                "title": str(r["title"]),
                "source": str(r["source"]),
                "period": r["period"],
                "chunk_count": int(r["chunk_count"]),
                "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
            }
            for r in rows
        ]

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to a document."""
        sql = text("DELETE FROM document_chunks WHERE doc_id = :doc_id")
        with self.engine.begin() as conn:
            res = conn.execute(sql, {"doc_id": doc_id})
        return int(res.rowcount or 0)
