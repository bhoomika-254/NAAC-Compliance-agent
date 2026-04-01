"""
Configuration module for the NAAC Compliance Intelligence System.

Loads environment variables and exposes them as typed settings.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Supabase
    supabase_db_url: str = "postgresql://postgres:password@localhost:5432/postgres"
    supabase_url: str = "https://your-project.supabase.co"
    supabase_anon_key: str = "your-anon-key"
    supabase_table: str = "chunks"

    # Hugging Face
    huggingface_api_token: str = "hf_placeholder"

    # LLM config
    llm_model_id: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # Ingestion config
    sliding_window_pages: int = 5
    query_retrieval_limit: int = 4
    max_retries: int = 5
    retry_wait_seconds: int = 10
    llm_timeout_seconds: int = 60

    # Server
    backend_port: int = 8000
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


@lru_cache()
def get_settings() -> Settings:
    """Cached singleton for application settings."""
    return Settings()
