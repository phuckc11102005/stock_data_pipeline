"""Document parsing and overlapping text chunking for financial RAG."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.settings import settings

_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(slots=True)
class DocumentChunk:
    """A single chunk of a financial document ready for embedding and storage."""

    doc_id: str
    symbol: str | None
    title: str
    source: str
    period: str | None
    chunk_index: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Clean excessive whitespace while preserving paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def make_doc_id(
    source: str, symbol: str | None = None, period: str | None = None
) -> str:
    """Create a deterministic document identifier for idempotent upserts."""
    key = f"{(symbol or 'GENERAL').upper()}::{period or 'NA'}::{source.strip()}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    prefix = (symbol or "doc").lower()
    return f"{prefix}_{digest}"


def extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Extract text page-by-page from a PDF byte payload using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text:
            pages.append((idx, text))
    return pages


class DocumentChunker:
    """Paragraph-aware overlapping text chunker for PDF, Markdown, and plain text."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.rag_chunk_size
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.rag_chunk_overlap
        )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    def split_text(self, text: str) -> list[str]:
        """Split normalized text into overlapping chunks respecting paragraph breaks."""
        cleaned = normalize_text(text)
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        chunks: list[str] = []
        current = ""

        for para in paragraphs:
            if len(para) > self.chunk_size:
                if current:
                    chunks.append(current.strip())
                    current = ""
                step = self.chunk_size - self.chunk_overlap
                for start in range(0, len(para), step):
                    piece = para[start : start + self.chunk_size].strip()
                    if piece:
                        chunks.append(piece)
                continue

            candidate = f"{current}\n\n{para}" if current else para
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                overlap_tail = (
                    current[-self.chunk_overlap :].strip()
                    if self.chunk_overlap > 0
                    else ""
                )
                current = f"{overlap_tail}\n\n{para}".strip() if overlap_tail else para
                if len(current) > self.chunk_size:
                    current = para

        if current:
            chunks.append(current.strip())

        return chunks

    def chunk_text_document(
        self,
        text: str,
        *,
        title: str,
        source: str,
        symbol: str | None = None,
        period: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Chunk a plain text or Markdown document."""
        norm_symbol = symbol.upper().strip() if symbol else None
        doc_id = make_doc_id(source=source, symbol=norm_symbol, period=period)
        pieces = self.split_text(text)
        base_meta = dict(extra_metadata or {})
        return [
            DocumentChunk(
                doc_id=doc_id,
                symbol=norm_symbol,
                title=title,
                source=source,
                period=period,
                chunk_index=idx,
                content=piece,
                metadata={**base_meta, "chunk_index": idx, "total_chunks": len(pieces)},
            )
            for idx, piece in enumerate(pieces)
        ]

    def chunk_pdf_bytes(
        self,
        pdf_bytes: bytes,
        *,
        title: str,
        source: str,
        symbol: str | None = None,
        period: str | None = None,
    ) -> list[DocumentChunk]:
        """Extract and chunk a PDF document while preserving page numbers."""
        norm_symbol = symbol.upper().strip() if symbol else None
        doc_id = make_doc_id(source=source, symbol=norm_symbol, period=period)
        pages = extract_pdf_pages(pdf_bytes)
        chunks: list[DocumentChunk] = []
        chunk_idx = 0
        for page_num, page_text in pages:
            for piece in self.split_text(page_text):
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        symbol=norm_symbol,
                        title=title,
                        source=source,
                        period=period,
                        chunk_index=chunk_idx,
                        content=piece,
                        metadata={"page": page_num, "chunk_index": chunk_idx},
                    )
                )
                chunk_idx += 1
        return chunks

    def chunk_file(
        self,
        file_path: Path,
        *,
        symbol: str | None = None,
        period: str | None = None,
        title: str | None = None,
    ) -> list[DocumentChunk]:
        """Load and chunk a local .pdf, .md, or .txt file."""
        resolved_title = title or file_path.stem.replace("_", " ").replace("-", " ")
        resolved_symbol = symbol or _infer_symbol_from_filename(file_path.name)
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self.chunk_pdf_bytes(
                file_path.read_bytes(),
                title=resolved_title,
                source=file_path.name,
                symbol=resolved_symbol,
                period=period,
            )
        text = file_path.read_text(encoding="utf-8")
        return self.chunk_text_document(
            text,
            title=resolved_title,
            source=file_path.name,
            symbol=resolved_symbol,
            period=period,
        )


def _infer_symbol_from_filename(filename: str) -> str | None:
    """Infer a 3-letter HOSE ticker prefix (e.g. FPT_2025_Summary.md -> FPT)."""
    match = re.match(r"^([A-Z]{3})[_\-\s.]", filename)
    return match.group(1) if match else None
