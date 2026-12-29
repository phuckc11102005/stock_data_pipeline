"""LLM factory supporting Gemini API, OpenAI, and Ollama."""

from __future__ import annotations

from typing import Any

import structlog

from config.settings import settings

logger = structlog.get_logger(__name__)


def build_chat_model(
    provider: str | None = None,
    temperature: float = 0.1,
) -> Any | None:
    """Instantiate a LangChain chat model from environment settings.

    Returns None when API credentials are missing so callers can fall back
    gracefully in offline/test environments.
    """
    chosen = (provider or settings.llm_provider).lower()

    if chosen == "gemini":
        if not settings.gemini_api_key:
            logger.info(
                "llm_skipped", provider="gemini", reason="missing_gemini_api_key"
            )
            return None
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=temperature,
        )

    if chosen == "openai":
        if not settings.openai_api_key:
            logger.info(
                "llm_skipped", provider="openai", reason="missing_openai_api_key"
            )
            return None
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )

    if chosen == "ollama":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.ollama_model,
            base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
            api_key="ollama",
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {chosen}")
