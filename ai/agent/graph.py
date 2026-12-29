"""LangGraph stateful AI Agent combining HOSE SQL tools and pgvector RAG."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

import structlog
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from ai.llm import build_chat_model
from ai.tools.rag_tools import FinancialDocumentRetriever
from ai.tools.sql_tools import HOSEDatabaseReader

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = """Bạn là Trợ lý Nghiên cứu Chứng khoán HOSE (Việt Nam) của hệ thống Stock Data Pipeline.
Nhiệm vụ của bạn là trả lời chính xác, khách quan và có dẫn chứng dựa trên các công cụ được cung cấp:
1. Dùng `get_stock_technicals` khi người dùng hỏi về giá, RSI, MACD, SMA, Bollinger Bands hoặc khối lượng của một mã cụ thể (ví dụ FPT, VCB, HPG, VNINDEX).
2. Dùng `screen_hose_signals` khi người dùng muốn lọc cổ phiếu theo RSI, khối lượng đột biến hoặc tín hiệu kỹ thuật gần đây.
3. Dùng `get_intraday_anomalies` khi người dùng hỏi về lệnh cá mập (WHALE_TRADE), đột biến khối lượng trong phiên hoặc áp sát trần/sàn.
4. Dùng `search_financial_documents` khi người dùng hỏi về kết quả kinh doanh, động lực tăng trưởng, rủi ro hoặc nội dung trong báo cáo doanh nghiệp.

Quy tắc bắt buộc:
- KHÔNG tự bịa số liệu giá, RSI, doanh thu hay tin tức nếu công cụ không trả về.
- Khi trích xuất thông tin từ tài liệu RAG, luôn ghi rõ nguồn trích dẫn theo đúng định dạng `[SYMBOL | source, chunk/trang]`.
- Trả lời ngắn gọn, rõ ràng bằng tiếng Việt, có cấu trúc gạch đầu dòng khi phân tích.
- Luôn kèm lưu ý ngắn rằng thông tin chỉ phục vụ nghiên cứu, không phải khuyến nghị đầu tư.
"""

_SYMBOL_RE = re.compile(r"\b(VNINDEX|VN30|[A-Z]{3})\b")
_RSI_LT_RE = re.compile(r"rsi\s*(?:<|<=|dưới|nhỏ hơn)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_RSI_GT_RE = re.compile(r"rsi\s*(?:>|>=|trên|lớn hơn)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_COMMON_NON_TICKERS = {
    "RSI",
    "EMA",
    "SMA",
    "RAG",
    "LLM",
    "MCP",
    "SQL",
    "API",
    "PDF",
    "HOSE",
    "VND",
    "USD",
    "JPY",
    "FDI",
    "NIM",
    "CAR",
    "NPL",
    "LLR",
    "HRC",
    "GPU",
    "CHO",
    "SAO",
    "MUA",
    "BAN",
    "NAY",
    "THE",
    "AND",
    "FOR",
    "TOP",
    "ALL",
    "MAX",
    "MIN",
    "NOT",
    "HOW",
    "WHY",
    "CAN",
    "NEW",
    "OLD",
    "LOW",
    "ROI",
}


class AgentState(TypedDict):
    """LangGraph conversation state."""

    messages: Annotated[list[BaseMessage], add_messages]
    steps: int


@dataclass(slots=True)
class ToolTrace:
    """Audit record of a single tool invocation."""

    name: str
    args: dict[str, Any]
    summary: str


@dataclass(slots=True)
class AgentResponse:
    """Structured output returned by HOSEAgent.ask()."""

    answer: str
    tool_calls: list[ToolTrace] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    provider: str = "fallback"


class StockAIBrief(BaseModel):
    """Structured AI summary combining HOSE technicals and RAG fundamentals."""

    symbol: str
    technical_bias: str = Field(
        description="Xu hướng kỹ thuật tổng quan: BULLISH | BEARISH | NEUTRAL"
    )
    summary: str
    key_indicators: dict[str, Any] = Field(default_factory=dict)
    fundamental_highlights: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


def _extract_symbol_hint(question: str) -> str | None:
    try:
        from config.symbols import load_symbols_config

        known = set(load_symbols_config().all_symbols)
    except Exception:
        known = {
            "VNINDEX",
            "VN30",
            "FPT",
            "VCB",
            "HPG",
            "VIC",
            "VHM",
            "MWG",
            "TCB",
            "MBB",
        }

    # Pass 1: Match known HOSE symbols case-insensitively
    for token in re.findall(r"\b[A-Za-z0-9]{3,7}\b", question):
        up = token.upper()
        if up in known:
            return up

    # Pass 2: Match explicit uppercase 3-letter tickers in original text
    for match in _SYMBOL_RE.findall(question):
        if match not in _COMMON_NON_TICKERS:
            return match
    return None


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif (
                isinstance(item, dict)
                and item.get("type") == "text"
                and item.get("text")
            ):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content or "")


def _compute_technical_bias(latest: dict[str, Any] | None) -> str:
    if not latest:
        return "NEUTRAL"
    score = 0
    rsi = latest.get("rsi14")
    close = latest.get("close")
    sma20 = latest.get("sma20")
    sma50 = latest.get("sma50")
    macd_hist = latest.get("macd_hist")

    if isinstance(rsi, (int, float)):
        if rsi < 35:
            score += 1
        elif rsi > 70:
            score -= 1
    if isinstance(close, (int, float)) and isinstance(sma20, (int, float)):
        score += 1 if close >= sma20 else -1
    if isinstance(sma20, (int, float)) and isinstance(sma50, (int, float)):
        score += 1 if sma20 >= sma50 else -1
    if isinstance(macd_hist, (int, float)):
        score += 1 if macd_hist > 0 else -1

    if score >= 2:
        return "BULLISH"
    if score <= -2:
        return "BEARISH"
    return "NEUTRAL"


class HOSEAgent:
    """Stateful LangGraph AI Agent for HOSE technical & fundamental research."""

    def __init__(
        self,
        *,
        db_reader: HOSEDatabaseReader | None = None,
        retriever: FinancialDocumentRetriever | None = None,
        llm: Any | None = None,
        max_steps: int = 5,
    ) -> None:
        self.db_reader = db_reader or HOSEDatabaseReader()
        self.retriever = retriever or FinancialDocumentRetriever()
        self.max_steps = max_steps
        self.llm = llm if llm is not None else build_chat_model()
        self._tools = self._build_tools()
        self._tool_map = {tool.name: tool for tool in self._tools}
        self._graph = self._compile_graph() if self.llm is not None else None

    def _build_tools(self) -> list[StructuredTool]:
        def _get_stock_technicals(symbol: str, days: int = 5) -> str:
            data = self.db_reader.get_stock_technicals(symbol=symbol, days=days)
            return json.dumps(data, ensure_ascii=False)

        def _screen_hose_signals(
            signal_type: str | None = None,
            strength: str | None = None,
            max_rsi: float | None = None,
            min_rsi: float | None = None,
            min_volume_ratio: float | None = None,
            limit: int = 10,
        ) -> str:
            data = self.db_reader.screen_hose_signals(
                signal_type=signal_type,
                strength=strength,
                max_rsi=max_rsi,
                min_rsi=min_rsi,
                min_volume_ratio=min_volume_ratio,
                limit=limit,
            )
            return json.dumps(data, ensure_ascii=False)

        def _get_intraday_anomalies(
            symbol: str | None = None,
            alert_type: str | None = None,
            limit: int = 10,
        ) -> str:
            data = self.db_reader.get_intraday_anomalies(
                symbol=symbol,
                alert_type=alert_type,
                limit=limit,
            )
            return json.dumps(data, ensure_ascii=False)

        def _search_financial_documents(
            query: str,
            symbol: str | None = None,
            top_k: int = 5,
        ) -> str:
            data = self.retriever.search_financial_documents(
                query=query,
                symbol=symbol,
                top_k=top_k,
            )
            return json.dumps(data, ensure_ascii=False)

        return [
            StructuredTool.from_function(
                func=_get_stock_technicals,
                name="get_stock_technicals",
                description="Lấy dữ liệu OHLCV và chỉ số kỹ thuật (RSI14, MACD, SMA20/50/200, Bollinger Bands, Volume Ratio) mới nhất cho một mã HOSE (ví dụ: FPT, VCB, HPG, VNINDEX).",
            ),
            StructuredTool.from_function(
                func=_screen_hose_signals,
                name="screen_hose_signals",
                description="Lọc cổ phiếu HOSE theo tín hiệu kỹ thuật gần đây hoặc theo ngưỡng RSI / Volume Ratio.",
            ),
            StructuredTool.from_function(
                func=_get_intraday_anomalies,
                name="get_intraday_anomalies",
                description="Tra cứu cảnh báo bất thường trong phiên HOSE như lệnh cá mập (WHALE_TRADE), đột biến khối lượng (INTRADAY_VOL_SPIKE) hoặc áp sát trần/sàn.",
            ),
            StructuredTool.from_function(
                func=_search_financial_documents,
                name="search_financial_documents",
                description="Tìm kiếm ngữ nghĩa trong kho báo cáo tài chính & phân tích doanh nghiệp (pgvector RAG) để trả lời câu hỏi về kết quả kinh doanh, động lực tăng trưởng và rủi ro.",
            ),
        ]

    def _compile_graph(self) -> Any:
        if self.llm is None:
            raise RuntimeError("LLM is not configured for graph compilation.")
        llm_with_tools = self.llm.bind_tools(self._tools)

        def agent_node(state: AgentState) -> dict[str, Any]:
            response = llm_with_tools.invoke(state["messages"])
            return {"messages": [response], "steps": state.get("steps", 0) + 1}

        def tool_node(state: AgentState) -> dict[str, Any]:
            last_msg = state["messages"][-1]
            tool_messages: list[ToolMessage] = []
            for call in getattr(last_msg, "tool_calls", []) or []:
                name = call["name"]
                args = call.get("args", {})
                tool_fn = self._tool_map.get(name)
                if tool_fn is None:
                    content = json.dumps({"error": f"Unknown tool: {name}"})
                else:
                    try:
                        content = str(tool_fn.invoke(args))
                    except Exception as exc:
                        logger.warning("agent_tool_error", tool=name, error=str(exc))
                        content = json.dumps({"error": str(exc)}, ensure_ascii=False)
                tool_messages.append(
                    ToolMessage(
                        content=content,
                        tool_call_id=str(call.get("id", name)),
                        name=name,
                    )
                )
            return {"messages": tool_messages}

        def should_continue(state: AgentState) -> str:
            last_msg = state["messages"][-1]
            has_tool_calls = bool(getattr(last_msg, "tool_calls", None))
            if has_tool_calls and state.get("steps", 0) < self.max_steps:
                return "tools"
            return END

        builder: StateGraph = StateGraph(AgentState)
        builder.add_node("agent", agent_node)
        builder.add_node("tools", tool_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", END: END}
        )
        builder.add_edge("tools", "agent")
        return builder.compile()

    def ask(
        self,
        question: str,
        *,
        session_history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        """Answer a user question using LangGraph tool calling or deterministic fallback."""
        start = time.perf_counter()
        if self._graph is None:
            resp = self._run_fallback_workflow(question)
            resp.latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return resp

        messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in (session_history or [])[-6:]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=question))

        try:
            final_state = self._graph.invoke({"messages": messages, "steps": 0})
            out_messages: list[BaseMessage] = final_state["messages"]
        except Exception as exc:
            logger.warning("langgraph_invoke_failed_using_fallback", error=str(exc))
            resp = self._run_fallback_workflow(question)
            resp.latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return resp

        traces: list[ToolTrace] = []
        citations: list[str] = []
        for msg in out_messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    traces.append(
                        ToolTrace(
                            name=str(call["name"]),
                            args=dict(call.get("args", {})),
                            summary="invoked",
                        )
                    )
            elif isinstance(msg, ToolMessage):
                try:
                    parsed = json.loads(str(msg.content))
                    if isinstance(parsed, dict) and "citations" in parsed:
                        for c in parsed["citations"]:
                            if c not in citations:
                                citations.append(str(c))
                except json.JSONDecodeError:
                    pass

        final_answer = (
            _extract_text_content(out_messages[-1].content) if out_messages else ""
        )
        return AgentResponse(
            answer=final_answer,
            tool_calls=traces,
            citations=citations,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            provider="langgraph",
        )

    def _run_fallback_workflow(self, question: str) -> AgentResponse:
        """Deterministic tool-routing workflow when LLM credentials are not configured."""
        q_lower = question.lower()
        symbol = _extract_symbol_hint(question)
        traces: list[ToolTrace] = []
        citations: list[str] = []
        sections: list[str] = []

        wants_intraday = any(
            kw in q_lower
            for kw in (
                "cá mập",
                "whale",
                "intraday",
                "trong phiên",
                "đột biến khối lượng",
                "trần",
                "sàn",
            )
        )
        wants_screen = any(
            kw in q_lower
            for kw in (
                "lọc",
                "mã nào",
                "tín hiệu",
                "quá bán",
                "quá mua",
                "rsi <",
                "rsi >",
                "signal",
            )
        )
        wants_rag = any(
            kw in q_lower
            for kw in (
                "báo cáo",
                "doanh thu",
                "lợi nhuận",
                "rủi ro",
                "động lực",
                "triển vọng",
                "cơ bản",
                "nợ xấu",
                "ai factory",
                "dung quất",
                "catalyst",
                "hrc",
                "nim",
                "casa",
            )
        )
        wants_tech = bool(symbol) and any(
            kw in q_lower
            for kw in (
                "kỹ thuật",
                "giá",
                "rsi",
                "macd",
                "sma",
                "bollinger",
                "chỉ số",
                "phân tích",
                "tóm tắt",
            )
        )

        # Default routing if intent is general
        if not any((wants_intraday, wants_screen, wants_rag, wants_tech)):
            if symbol:
                wants_tech = True
                wants_rag = True
            else:
                wants_rag = True

        if wants_intraday:
            args = {"symbol": symbol, "limit": 5}
            try:
                data = self.db_reader.get_intraday_anomalies(symbol=symbol, limit=5)
                traces.append(
                    ToolTrace(
                        "get_intraday_anomalies", args, f"{data['count']} anomalies"
                    )
                )
                if data["anomalies"]:
                    lines = [
                        f"- **{a['symbol']}** ({a['alert_type']} | {a['severity']}): {a.get('message') or a.get('price')}"
                        for a in data["anomalies"][:5]
                    ]
                    sections.append(
                        "**Cảnh báo Intraday HOSE gần đây:**\n" + "\n".join(lines)
                    )
                else:
                    sections.append(
                        "Hiện chưa có cảnh báo intraday bất thường nào phù hợp trong cơ sở dữ liệu."
                    )
            except Exception as exc:
                traces.append(
                    ToolTrace("get_intraday_anomalies", args, f"error: {exc}")
                )

        if wants_screen:
            rsi_lt = _RSI_LT_RE.search(question)
            rsi_gt = _RSI_GT_RE.search(question)
            max_rsi = (
                float(rsi_lt.group(1))
                if rsi_lt
                else (30.0 if "quá bán" in q_lower else None)
            )
            min_rsi = (
                float(rsi_gt.group(1))
                if rsi_gt
                else (70.0 if "quá mua" in q_lower else None)
            )
            screen_args: dict[str, Any] = {
                "max_rsi": max_rsi,
                "min_rsi": min_rsi,
                "limit": 10,
            }
            try:
                data = self.db_reader.screen_hose_signals(
                    max_rsi=max_rsi, min_rsi=min_rsi, limit=10
                )
                traces.append(
                    ToolTrace(
                        "screen_hose_signals", screen_args, f"{data['count']} matches"
                    )
                )
                if data["matches"]:
                    lines = [
                        f"- **{m['symbol']}**: close={m.get('close', m.get('close_price'))}, RSI14={m.get('rsi14', 'N/A')}, signal={m.get('signal_type', 'TA')}"
                        for m in data["matches"][:5]
                    ]
                    sections.append(
                        "**Kết quả lọc tín hiệu HOSE:**\n" + "\n".join(lines)
                    )
                else:
                    sections.append(
                        "Không tìm thấy mã HOSE nào thoả điều kiện lọc hiện tại."
                    )
            except Exception as exc:
                traces.append(
                    ToolTrace("screen_hose_signals", screen_args, f"error: {exc}")
                )

        if wants_tech and symbol:
            args = {"symbol": symbol, "days": 5}
            try:
                data = self.db_reader.get_stock_technicals(symbol=symbol, days=5)
                traces.append(
                    ToolTrace("get_stock_technicals", args, f"{data['count']} sessions")
                )
                latest = data.get("latest")
                if latest:
                    bias = _compute_technical_bias(latest)
                    sections.append(
                        f"**Chỉ số kỹ thuật {symbol}** (Xu hướng: **{bias}**):\n"
                        f"- Giá đóng cửa: `{latest.get('close')}` ({latest.get('pct_change')}%)\n"
                        f"- RSI(14): `{latest.get('rsi14')}` | MACD Hist: `{latest.get('macd_hist')}`\n"
                        f"- SMA20: `{latest.get('sma20')}` | SMA50: `{latest.get('sma50')}` | Vol Ratio: `{latest.get('volume_ratio')}`"
                    )
                else:
                    sections.append(
                        f"Chưa có dữ liệu chỉ số kỹ thuật cho mã **{symbol}** trong PostgreSQL."
                    )
            except Exception as exc:
                traces.append(ToolTrace("get_stock_technicals", args, f"error: {exc}"))

        if wants_rag:
            args = {"query": question, "symbol": symbol, "top_k": 3}
            try:
                data = self.retriever.search_financial_documents(
                    query=question, symbol=symbol, top_k=3
                )
                traces.append(
                    ToolTrace(
                        "search_financial_documents", args, f"{data['count']} passages"
                    )
                )
                citations.extend(data.get("citations", []))
                if data["passages"]:
                    lines = [
                        f"- {p['content'][:650].strip()} {p['citation']}"
                        for p in data["passages"]
                    ]
                    sections.append(
                        "**Thông tin từ tài liệu doanh nghiệp (RAG):**\n"
                        + "\n".join(lines)
                    )
                else:
                    sections.append(
                        "Chưa tìm thấy đoạn tài liệu liên quan trong kho pgvector."
                    )
            except Exception as exc:
                traces.append(
                    ToolTrace("search_financial_documents", args, f"error: {exc}")
                )

        body = (
            "\n\n".join(sections)
            if sections
            else "Không có dữ liệu phù hợp để trả lời câu hỏi này."
        )
        footer = "\n\n*Lưu ý: Thông tin tổng hợp tự động phục vụ nghiên cứu, không phải khuyến nghị đầu tư.*"
        return AgentResponse(
            answer=body + footer,
            tool_calls=traces,
            citations=citations,
            provider="fallback",
        )

    def generate_stock_brief(self, symbol: str) -> StockAIBrief:
        """Generate a structured JSON brief combining technical indicators and RAG documents."""
        clean_symbol = symbol.strip().upper()
        tech_data: dict[str, Any] = {"latest": None}
        rag_data: dict[str, Any] = {"passages": [], "citations": []}

        try:
            tech_data = self.db_reader.get_stock_technicals(symbol=clean_symbol, days=5)
        except Exception as exc:
            logger.warning("brief_sql_failed", symbol=clean_symbol, error=str(exc))

        try:
            rag_data = self.retriever.search_financial_documents(
                query=f"Tổng quan động lực tăng trưởng và rủi ro {clean_symbol}",
                symbol=clean_symbol,
                top_k=4,
            )
        except Exception as exc:
            logger.warning("brief_rag_failed", symbol=clean_symbol, error=str(exc))

        latest = tech_data.get("latest")
        bias = _compute_technical_bias(latest)
        highlights: list[str] = []
        risks: list[str] = []
        for p in rag_data.get("passages", []):
            text_content = str(p["content"])
            if "rủi ro" in text_content.lower():
                risks.append(f"{text_content[:220].strip()} {p['citation']}")
            else:
                highlights.append(f"{text_content[:220].strip()} {p['citation']}")

        summary = (
            f"Mã {clean_symbol} hiện có xu hướng kỹ thuật {bias} "
            f"(close={latest.get('close') if latest else 'N/A'}, RSI14={latest.get('rsi14') if latest else 'N/A'}) "
            f"với {len(rag_data.get('passages', []))} đoạn tài liệu phân tích được đối chiếu từ pgvector."
        )
        return StockAIBrief(
            symbol=clean_symbol,
            technical_bias=bias,
            summary=summary,
            key_indicators=latest or {},
            fundamental_highlights=highlights[:3],
            risks=risks[:3],
            citations=list(rag_data.get("citations", [])),
        )
