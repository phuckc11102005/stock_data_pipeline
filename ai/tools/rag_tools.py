"""RAG retrieval tool wrapping EmbeddingClient and PgVectorStore."""

from __future__ import annotations

from typing import Any

from ai.embeddings import EmbeddingClient
from ai.rag.vector_store import PgVectorStore
from config.settings import settings


class FinancialDocumentRetriever:
    """Hybrid semantic + keyword retriever over pgvector financial documents."""

    def __init__(
        self,
        *,
        embedder: EmbeddingClient | None = None,
        store: PgVectorStore | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingClient()
        self.store = store or PgVectorStore()

    def search_financial_documents(
        self,
        query: str,
        *,
        symbol: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Search indexed financial reports and return grounded passages with citations."""
        k = max(1, min(int(top_k or settings.rag_top_k), 10))
        query_vec = self.embedder.embed_query(query)
        chunks = self.store.hybrid_search(
            query=query,
            query_embedding=query_vec,
            symbol=symbol,
            top_k=k,
        )
        passages = [
            {
                "citation": c.format_citation(),
                "symbol": c.symbol,
                "title": c.title,
                "source": c.source,
                "period": c.period,
                "score": c.score,
                "vector_score": c.vector_score,
                "keyword_score": c.keyword_score,
                "content": c.content,
            }
            for c in chunks
        ]
        return {
            "query": query,
            "symbol_filter": symbol.upper() if symbol else None,
            "count": len(passages),
            "citations": [p["citation"] for p in passages],
            "passages": passages,
        }
