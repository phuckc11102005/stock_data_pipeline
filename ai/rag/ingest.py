"""RAG ingestion pipeline CLI & programmatic interface."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import structlog

from ai.embeddings import EmbeddingClient
from ai.rag.chunker import DocumentChunker
from ai.rag.vector_store import PgVectorStore

logger = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass(slots=True)
class IngestionResult:
    """Summary of a document ingestion operation."""

    doc_id: str
    source: str
    symbol: str | None
    chunks_indexed: int


class RAGIngestionPipeline:
    """End-to-end document ingestion: parse -> chunk -> embed -> upsert pgvector."""

    def __init__(
        self,
        *,
        chunker: DocumentChunker | None = None,
        embedder: EmbeddingClient | None = None,
        store: PgVectorStore | None = None,
    ) -> None:
        self.chunker = chunker or DocumentChunker()
        self.embedder = embedder or EmbeddingClient()
        self.store = store or PgVectorStore()

    def ingest_text(
        self,
        text: str,
        *,
        title: str,
        source: str,
        symbol: str | None = None,
        period: str | None = None,
    ) -> IngestionResult:
        """Chunk, embed, and store a raw text or Markdown document."""
        chunks = self.chunker.chunk_text_document(
            text,
            title=title,
            source=source,
            symbol=symbol,
            period=period,
        )
        if not chunks:
            return IngestionResult(
                doc_id="", source=source, symbol=symbol, chunks_indexed=0
            )

        embeddings = self.embedder.embed_texts([c.content for c in chunks])
        count = self.store.upsert_chunks(chunks, embeddings)
        return IngestionResult(
            doc_id=chunks[0].doc_id,
            source=source,
            symbol=chunks[0].symbol,
            chunks_indexed=count,
        )

    def ingest_pdf_bytes(
        self,
        pdf_bytes: bytes,
        *,
        title: str,
        source: str,
        symbol: str | None = None,
        period: str | None = None,
    ) -> IngestionResult:
        """Parse, chunk, embed, and store a PDF document."""
        chunks = self.chunker.chunk_pdf_bytes(
            pdf_bytes,
            title=title,
            source=source,
            symbol=symbol,
            period=period,
        )
        if not chunks:
            return IngestionResult(
                doc_id="", source=source, symbol=symbol, chunks_indexed=0
            )

        embeddings = self.embedder.embed_texts([c.content for c in chunks])
        count = self.store.upsert_chunks(chunks, embeddings)
        return IngestionResult(
            doc_id=chunks[0].doc_id,
            source=source,
            symbol=chunks[0].symbol,
            chunks_indexed=count,
        )

    def ingest_file(
        self,
        file_path: Path,
        *,
        symbol: str | None = None,
        period: str | None = None,
    ) -> IngestionResult:
        """Ingest a single local .pdf, .md, or .txt file."""
        chunks = self.chunker.chunk_file(file_path, symbol=symbol, period=period)
        if not chunks:
            return IngestionResult(
                doc_id="", source=file_path.name, symbol=symbol, chunks_indexed=0
            )
        embeddings = self.embedder.embed_texts([c.content for c in chunks])
        count = self.store.upsert_chunks(chunks, embeddings)
        return IngestionResult(
            doc_id=chunks[0].doc_id,
            source=file_path.name,
            symbol=chunks[0].symbol,
            chunks_indexed=count,
        )

    def ingest_directory(self, directory: Path) -> list[IngestionResult]:
        """Ingest all supported documents in a directory."""
        results: list[IngestionResult] = []
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                res = self.ingest_file(path)
                results.append(res)
                logger.info(
                    "ingested_document",
                    source=res.source,
                    symbol=res.symbol,
                    chunks=res.chunks_indexed,
                )
        return results


def main() -> None:
    """CLI entrypoint for ingesting local financial documents into pgvector."""
    parser = argparse.ArgumentParser(
        description="Ingest financial documents into pgvector"
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("data/sample_docs"),
        help="Directory containing .md, .txt, or .pdf files",
    )
    args = parser.parse_args()

    pipeline = RAGIngestionPipeline()
    pipeline.store.ensure_schema()
    results = pipeline.ingest_directory(args.dir)
    total_chunks = sum(r.chunks_indexed for r in results)
    print(f"Indexed {len(results)} documents ({total_chunks} chunks) into pgvector.")


if __name__ == "__main__":
    main()
