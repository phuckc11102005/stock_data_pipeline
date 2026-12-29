"""Unit tests for the pgvector RAG pipeline (embeddings, chunker, store, ingest)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai.embeddings import EmbeddingClient, LocalHashEmbedder
from ai.rag.chunker import DocumentChunk, DocumentChunker, make_doc_id, normalize_text
from ai.rag.ingest import RAGIngestionPipeline
from ai.rag.vector_store import (
    PgVectorStore,
    RetrievedChunk,
    _keyword_overlap_score,
    _vector_literal,
)


@pytest.mark.unit
def test_local_hash_embedder_is_deterministic_and_normalized() -> None:
    embedder = LocalHashEmbedder(dim=768)
    v1 = embedder.embed_query("FPT AI Factory NVIDIA GPU Cloud")
    v2 = embedder.embed_query("FPT AI Factory NVIDIA GPU Cloud")
    v3 = embedder.embed_query("HPG Dung Quat 2 thep cuon can nong HRC")

    assert len(v1) == 768
    assert v1 == v2
    sim_same = sum(a * b for a, b in zip(v1, v2, strict=True))
    sim_diff = sum(a * b for a, b in zip(v1, v3, strict=True))
    assert sim_same == pytest.approx(1.0, abs=1e-4)
    assert sim_same > sim_diff


@pytest.mark.unit
def test_embedding_client_falls_back_when_no_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ai.embeddings.settings.gemini_api_key", "")
    client = EmbeddingClient(provider="gemini", dim=768)
    assert not client.is_remote
    vecs = client.embed_texts(["FPT tăng trưởng mạnh", "VCB nợ xấu thấp"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 768
    assert client.embed_texts([]) == []


@pytest.mark.unit
def test_document_chunker_splits_with_overlap_and_infers_symbol(tmp_path: Path) -> None:
    chunker = DocumentChunker(chunk_size=120, chunk_overlap=20)
    sample_md = tmp_path / "FPT_2025_Summary.md"
    sample_md.write_text(
        "Đoạn một nói về doanh thu dịch vụ CNTT toàn cầu của FPT tăng trưởng mạnh tại Nhật Bản.\n\n"
        "Đoạn hai nói về AI Factory hợp tác cùng NVIDIA cung cấp hạ tầng GPU Cloud cho doanh nghiệp.\n\n"
        "Đoạn ba nói về rủi ro tỷ giá JPY/VND và chi phí khấu hao CAPEX trong giai đoạn đầu.",
        encoding="utf-8",
    )

    chunks = chunker.chunk_file(sample_md, period="2025")
    assert len(chunks) >= 2
    assert all(c.symbol == "FPT" for c in chunks)
    assert all(c.period == "2025" for c in chunks)
    assert chunks[0].doc_id == make_doc_id("FPT_2025_Summary.md", "FPT", "2025")
    assert normalize_text("a   b\r\n\r\n\r\nc") == "a b\n\nc"


@pytest.mark.unit
def test_chunker_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        DocumentChunker(chunk_size=100, chunk_overlap=100)


@pytest.mark.unit
def test_pgvector_store_upsert_and_hybrid_search_with_mock_engine() -> None:
    mock_conn = MagicMock()
    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_conn
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    store = PgVectorStore(engine=mock_engine)
    chunk = DocumentChunk(
        doc_id="fpt_123",
        symbol="FPT",
        title="FPT 2025",
        source="FPT_2025_Summary.md",
        period="2025",
        chunk_index=0,
        content="FPT hợp tác NVIDIA xây dựng AI Factory tại Việt Nam và Nhật Bản.",
        metadata={"page": 2},
    )
    count = store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]])
    assert count == 1
    assert mock_conn.execute.called
    assert _vector_literal([0.1, 0.2]) == "[0.100000,0.200000]"

    mock_conn.execute.return_value.mappings.return_value.all.return_value = [
        {
            "doc_id": "fpt_123",
            "symbol": "FPT",
            "title": "FPT 2025",
            "source": "FPT_2025_Summary.md",
            "period": "2025",
            "chunk_index": 0,
            "content": chunk.content,
            "metadata": {"page": 2},
            "vector_score": 0.88,
        }
    ]
    results = store.hybrid_search(
        "AI Factory NVIDIA", [0.1, 0.2, 0.3], symbol="FPT", top_k=3
    )
    assert len(results) == 1
    assert isinstance(results[0], RetrievedChunk)
    assert results[0].format_citation() == "[FPT | FPT_2025_Summary.md, trang 2]"
    assert _keyword_overlap_score("AI Factory", chunk.content) == 1.0


@pytest.mark.unit
def test_rag_ingestion_pipeline_end_to_end_mocked_store() -> None:
    mock_store = MagicMock(spec=PgVectorStore)
    mock_store.upsert_chunks.return_value = 2
    pipeline = RAGIngestionPipeline(
        chunker=DocumentChunker(chunk_size=100, chunk_overlap=10),
        embedder=EmbeddingClient(provider="gemini", dim=64),
        store=mock_store,
    )
    res = pipeline.ingest_text(
        "FPT mở rộng AI Factory.\n\n" + ("Doanh thu tăng trưởng ổn định. " * 6),
        title="FPT Brief",
        source="FPT_brief.md",
        symbol="fpt",
        period="2025",
    )
    assert res.symbol == "FPT"
    assert res.chunks_indexed == 2
    assert mock_store.upsert_chunks.called
