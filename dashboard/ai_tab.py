"""Streamlit Tab 5 — HOSE AI Research Assistant (FastAPI + LangGraph + pgvector RAG)."""

from __future__ import annotations

import uuid
from typing import Any

import httpx
import streamlit as st

from config.settings import settings


def _call_chat_api(
    question: str,
    session_id: str,
    history: list[dict[str, str]],
) -> dict[str, Any]:
    url = f"{settings.ai_api_url.rstrip('/')}/api/v1/chat"
    payload = {
        "question": question,
        "session_id": session_id,
        "history": history[-6:],
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return dict(resp.json())


def _upload_doc_api(
    filename: str,
    content: bytes,
    symbol: str | None,
    period: str | None,
) -> dict[str, Any]:
    url = f"{settings.ai_api_url.rstrip('/')}/api/v1/documents/upload"
    files = {"file": (filename, content)}
    data: dict[str, str] = {}
    if symbol:
        data["symbol"] = symbol.strip().upper()
    if period:
        data["period"] = period.strip()
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, files=files, data=data)
        resp.raise_for_status()
        return dict(resp.json())


def render_ai_research_tab(selected_symbol: str) -> None:
    """Render the interactive AI Research Assistant tab inside Streamlit."""
    st.subheader("🤖 HOSE AI Research Assistant (LangGraph + pgvector RAG)")
    st.caption(
        f"Kết nối FastAPI Backend: `{settings.ai_api_url}` | "
        "Kết hợp truy vấn chỉ số kỹ thuật PostgreSQL + tìm kiếm báo cáo doanh nghiệp trên pgvector."
    )

    if "ai_session_id" not in st.session_state:
        st.session_state["ai_session_id"] = uuid.uuid4().hex[:12]
    if "ai_messages" not in st.session_state:
        st.session_state["ai_messages"] = []

    # Upload financial document expander
    with st.expander(
        "📄 Nạp tài liệu doanh nghiệp vào pgvector (PDF / Markdown / TXT)",
        expanded=False,
    ):
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            doc_symbol = st.text_input("Mã cổ phiếu (tuỳ chọn)", value=selected_symbol)
        with up_col2:
            doc_period = st.text_input("Kỳ báo cáo (VD: 2025, Q3/2025)", value="2025")
        uploaded = st.file_uploader("Chọn tệp tài liệu", type=["pdf", "md", "txt"])
        if uploaded is not None and st.button("📥 Index vào pgvector"):
            try:
                res = _upload_doc_api(
                    filename=uploaded.name,
                    content=uploaded.getvalue(),
                    symbol=doc_symbol or None,
                    period=doc_period or None,
                )
                st.success(
                    f"Đã index **{res['source']}** ({res['chunks_indexed']} chunks, doc_id=`{res['doc_id']}`)."
                )
            except Exception as exc:
                st.error(
                    f"Không thể nạp tài liệu qua FastAPI ({settings.ai_api_url}): {exc}"
                )

    # Quick sample prompts
    st.markdown("**Gợi ý câu hỏi nhanh:**")
    q_cols = st.columns(3)
    sample_prompts = [
        f"Phân tích kỹ thuật mã {selected_symbol} và động lực tăng trưởng từ báo cáo?",
        "Lọc các mã HOSE đang có RSI dưới 35 hoặc tín hiệu kỹ thuật nổi bật?",
        "Gần đây có cảnh báo lệnh cá mập hoặc đột biến khối lượng trong phiên không?",
    ]
    triggered_prompt: str | None = None
    for idx, (col, prompt_text) in enumerate(zip(q_cols, sample_prompts, strict=True)):
        if col.button(prompt_text, key=f"ai_sample_{idx}", use_container_width=True):
            triggered_prompt = prompt_text

    # Render prior chat turns
    for msg in st.session_state["ai_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                meta_parts: list[str] = []
                if msg.get("provider"):
                    meta_parts.append(f"engine: `{msg['provider']}`")
                if msg.get("latency_ms") is not None:
                    meta_parts.append(f"latency: `{msg['latency_ms']:.0f} ms`")
                if meta_parts:
                    st.caption(" | ".join(meta_parts))
                if msg.get("tool_calls"):
                    with st.expander(
                        f"🛠️ Tools đã gọi ({len(msg['tool_calls'])})", expanded=False
                    ):
                        st.json(msg["tool_calls"])
                if msg.get("citations"):
                    with st.expander(
                        f"📚 Nguồn trích dẫn RAG ({len(msg['citations'])})",
                        expanded=False,
                    ):
                        for cite in msg["citations"]:
                            st.markdown(f"- `{cite}`")

    user_input = st.chat_input(
        "Đặt câu hỏi về cổ phiếu HOSE, RSI/MACD, lệnh cá mập hoặc báo cáo tài chính..."
    )
    active_question = triggered_prompt or user_input
    if not active_question:
        return

    st.session_state["ai_messages"].append({"role": "user", "content": active_question})
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["ai_messages"][:-1]
        if m["role"] in ("user", "assistant")
    ]

    with st.spinner("AI Agent đang truy vấn PostgreSQL & pgvector..."):
        try:
            data = _call_chat_api(
                question=active_question,
                session_id=st.session_state["ai_session_id"],
                history=history_payload,
            )
            st.session_state["ai_messages"].append(
                {
                    "role": "assistant",
                    "content": data["answer"],
                    "tool_calls": data.get("tool_calls", []),
                    "citations": data.get("citations", []),
                    "latency_ms": data.get("latency_ms"),
                    "provider": data.get("provider"),
                }
            )
            st.rerun()
        except Exception as exc:
            st.error(
                f"Không kết nối được FastAPI Backend tại `{settings.ai_api_url}`. "
                f"Hãy chạy `uvicorn api.main:app --port 8000` hoặc `docker compose up -d api`. "
                f"Chi tiết: {exc}"
            )
