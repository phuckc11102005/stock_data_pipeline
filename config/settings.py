"""Application configuration module."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_secure: bool = False
    postgres_url: str = "postgresql://postgres:postgres@localhost:5432/stock_pipeline"
    telegram_bot_token: str = "default_token"
    telegram_chat_id: str = "default_chat_id"
    log_level: str = "INFO"
    environment: str = "development"

    # ─── AI / LLM / RAG / API Settings (v2.0) ────────────────
    llm_provider: str = "gemini"  # gemini | openai | ollama
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    embedding_dim: int = 768
    rag_top_k: int = 5
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 150
    ai_api_url: str = "http://localhost:8000"

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
