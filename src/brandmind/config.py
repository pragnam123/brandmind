"""Pydantic v2 runtime configuration."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+asyncpg://brandmind:brandmind@localhost:5432/brandmind"
    alembic_database_url: str = "postgresql+psycopg2://brandmind:brandmind@localhost:5432/brandmind"
    checkpoint_database_url: str = "postgresql://brandmind:brandmind@localhost:5432/brandmind"
    redis_url: str = "redis://localhost:6379/0"

    demo_mode: bool = True
    llm_base_url: str = "https://ai-gateway.kilo.ai/api/v1"
    llm_api_key: str = ""
    llm_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    llm_fallback_models: str = "z-ai/glm-5.3:free,kilo-auto/free"
    llm_timeout_seconds: float = 120.0

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True
    use_hash_embedder: bool = False

    url_fetch_timeout_seconds: float = 10.0
    url_max_bytes: int = 2 * 1024 * 1024
    url_max_redirects: int = 5
    chunk_max_words: int = 180
    chunk_overlap_words: int = 30

    context_token_budget: int = 1200
    agent_max_steps: int = 12
    agent_max_cost_usd: float = 0.25
    agent_step_timeout_seconds: float = 20.0
    agent_max_retries: int = 3
    metrics_csv_path: str = "data/campaign_metrics.csv"
    rate_limit_per_minute: int = 60


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
