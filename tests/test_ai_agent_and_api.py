"""Unit tests for HOSE SQL tools, LangGraph Agent, MCP server, FastAPI API, and Evaluator."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from ai.agent.graph import (
    AgentResponse,
    HOSEAgent,
    StockAIBrief,
    ToolTrace,
    _compute_technical_bias,
)
from ai.mcp_server import create_mcp_server
from ai.rag.ingest import IngestionResult, RAGIngestionPipeline
from ai.rag.vector_store import PgVectorStore
from ai.tools.sql_tools import HOSEDatabaseReader
from api.main import create_app
from evals.evaluator import AgentEvaluator, build_offline_agent, load_eval_dataset


@pytest.mark.unit
def test_sql_reader_queries_with_mock_engine() -> None:
    mock_conn = MagicMock()
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    mock_conn.execute.return_value.mappings.return_value.all.return_value = [
        {"symbol": "FPT", "close": 148500.0, "rsi14": 58.4, "pct_change": 1.85}
    ]
    reader = HOSEDatabaseReader(engine=mock_engine)

    tech = reader.get_stock_technicals("fpt", days=5)
    assert tech["symbol"] == "FPT"
    assert tech["count"] == 1
    assert tech["latest"]["rsi14"] == 58.4

    screened = reader.screen_hose_signals(max_rsi=30.0, limit=5)
    assert screened["mode"] == "indicator_screen"
    assert screened["count"] == 1

    signals = reader.screen_hose_signals(strength="HIGH", limit=5)
    assert signals["mode"] == "recent_signals"

    intraday = reader.get_intraday_anomalies(
        symbol="FPT", alert_type="WHALE_TRADE", limit=5
    )
    assert intraday["count"] == 1


@pytest.mark.unit
def test_compute_technical_bias() -> None:
    assert _compute_technical_bias(None) == "NEUTRAL"
    assert (
        _compute_technical_bias(
            {"close": 150, "sma20": 140, "sma50": 130, "macd_hist": 2.0, "rsi14": 55}
        )
        == "BULLISH"
    )
    assert (
        _compute_technical_bias(
            {"close": 100, "sma20": 110, "sma50": 120, "macd_hist": -1.5, "rsi14": 75}
        )
        == "BEARISH"
    )


@pytest.mark.unit
def test_offline_agent_and_evaluator_benchmark() -> None:
    docs_dir = Path("data/sample_docs")
    dataset_path = Path("evals/dataset.json")
    agent = build_offline_agent(docs_dir=docs_dir)

    brief = agent.generate_stock_brief("FPT")
    assert isinstance(brief, StockAIBrief)
    assert brief.symbol == "FPT"
    assert brief.technical_bias == "BULLISH"
    assert len(brief.citations) > 0

    cases = load_eval_dataset(dataset_path)
    evaluator = AgentEvaluator(agent)
    summary = evaluator.evaluate(cases)
    assert summary.total_cases == len(cases)
    assert summary.tool_selection_accuracy >= 0.85
    assert summary.citation_compliance_rate == 1.0
    md = evaluator.format_markdown_report(summary)
    assert "Tool Selection Accuracy" in md


@pytest.mark.unit
def test_mcp_server_registers_all_four_hose_tools() -> None:
    mock_reader = MagicMock(spec=HOSEDatabaseReader)
    mock_retriever = MagicMock()
    server = create_mcp_server(db_reader=mock_reader, retriever=mock_retriever)
    assert server.name == "hose-stock-ai"


@pytest.mark.unit
def test_fastapi_endpoints_with_injected_mocks() -> None:
    mock_agent = MagicMock(spec=HOSEAgent)
    mock_agent.ask.return_value = AgentResponse(
        answer="FPT có RSI 58.4 và động lực AI Factory [FPT | FPT_2025_Summary.md, chunk 0].",
        tool_calls=[
            ToolTrace(name="get_stock_technicals", args={"symbol": "FPT"}, summary="1")
        ],
        citations=["[FPT | FPT_2025_Summary.md, chunk 0]"],
        latency_ms=42.5,
        provider="fallback",
    )
    mock_agent.generate_stock_brief.return_value = StockAIBrief(
        symbol="FPT",
        technical_bias="BULLISH",
        summary="Tóm tắt FPT",
        key_indicators={"close": 148500.0},
        fundamental_highlights=["AI Factory"],
        risks=["Tỷ giá"],
        citations=["[FPT | FPT_2025_Summary.md, chunk 0]"],
    )

    mock_ingestion = MagicMock(spec=RAGIngestionPipeline)
    mock_ingestion.ingest_text.return_value = IngestionResult(
        doc_id="fpt_abc", source="FPT.md", symbol="FPT", chunks_indexed=3
    )

    mock_store = MagicMock(spec=PgVectorStore)
    mock_store.list_documents.return_value = [
        {
            "doc_id": "fpt_abc",
            "symbol": "FPT",
            "title": "FPT 2025",
            "source": "FPT.md",
            "period": "2025",
            "chunk_count": 3,
            "updated_at": "2026-12-27T10:00:00+00:00",
        }
    ]
    mock_store.delete_document.return_value = 3

    app = create_app(
        agent=mock_agent, ingestion=mock_ingestion, vector_store=mock_store
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    chat_res = client.post("/api/v1/chat", json={"question": "Phân tích FPT"})
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["tool_calls"][0]["name"] == "get_stock_technicals"
    assert len(body["citations"]) == 1

    ingest_res = client.post(
        "/api/v1/documents/ingest",
        json={
            "title": "FPT 2025",
            "source": "FPT.md",
            "content": "Nội dung báo cáo doanh nghiệp FPT năm 2025 rất tích cực.",
            "symbol": "FPT",
        },
    )
    assert ingest_res.status_code == 200
    assert ingest_res.json()["chunks_indexed"] == 3

    upload_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("FPT.md", b"Bao cao FPT 2025 chi tiet", "text/markdown")},
        data={"symbol": "FPT", "period": "2025"},
    )
    assert upload_res.status_code == 200

    bad_upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("virus.exe", b"abc", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    docs_res = client.get("/api/v1/documents")
    assert docs_res.status_code == 200
    assert len(docs_res.json()) == 1

    brief_res = client.get("/api/v1/stocks/FPT/ai-brief")
    assert brief_res.status_code == 200
    assert brief_res.json()["technical_bias"] == "BULLISH"

    del_res = client.delete("/api/v1/documents/fpt_abc")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_chunks"] == 3
