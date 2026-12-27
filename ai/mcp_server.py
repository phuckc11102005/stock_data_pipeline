"""Model Context Protocol (MCP) server exposing HOSE SQL & RAG tools.

Run via stdio transport:
    python -m ai.mcp_server
"""

from __future__ import annotations

import json
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp v1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from ai.tools.rag_tools import FinancialDocumentRetriever
from ai.tools.sql_tools import HOSEDatabaseReader


def create_mcp_server(
    *,
    db_reader: HOSEDatabaseReader | None = None,
    retriever: FinancialDocumentRetriever | None = None,
) -> _MCPServer:
    """Create and configure the HOSE Stock AI MCP server."""
    mcp = _MCPServer("hose-stock-ai")
    reader = db_reader or HOSEDatabaseReader()
    rag = retriever or FinancialDocumentRetriever()

    @mcp.tool()
    def get_stock_technicals(symbol: str, days: int = 5) -> str:
        """Lấy giá đóng cửa và chỉ số kỹ thuật (RSI14, MACD, SMA, BB) mới nhất của mã HOSE."""
        data: dict[str, Any] = reader.get_stock_technicals(symbol=symbol, days=days)
        return json.dumps(data, ensure_ascii=False)

    @mcp.tool()
    def screen_hose_signals(
        signal_type: str | None = None,
        strength: str | None = None,
        max_rsi: float | None = None,
        min_rsi: float | None = None,
        min_volume_ratio: float | None = None,
        limit: int = 10,
    ) -> str:
        """Lọc cổ phiếu sàn HOSE theo tín hiệu kỹ thuật hoặc ngưỡng RSI / Volume Ratio."""
        data = reader.screen_hose_signals(
            signal_type=signal_type,
            strength=strength,
            max_rsi=max_rsi,
            min_rsi=min_rsi,
            min_volume_ratio=min_volume_ratio,
            limit=limit,
        )
        return json.dumps(data, ensure_ascii=False)

    @mcp.tool()
    def get_intraday_anomalies(
        symbol: str | None = None,
        alert_type: str | None = None,
        limit: int = 10,
    ) -> str:
        """Tra cứu cảnh báo bất thường trong phiên HOSE (WHALE_TRADE, INTRADAY_VOL_SPIKE, NEAR_CEILING_FLOOR)."""
        data = reader.get_intraday_anomalies(
            symbol=symbol,
            alert_type=alert_type,
            limit=limit,
        )
        return json.dumps(data, ensure_ascii=False)

    @mcp.tool()
    def search_financial_documents(
        query: str,
        symbol: str | None = None,
        top_k: int = 5,
    ) -> str:
        """Tìm kiếm ngữ nghĩa trong báo cáo tài chính/doanh nghiệp HOSE lưu trên pgvector."""
        data = rag.search_financial_documents(query=query, symbol=symbol, top_k=top_k)
        return json.dumps(data, ensure_ascii=False)

    return mcp


def main() -> None:
    """Run the MCP server over stdio."""
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
