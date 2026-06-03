"""Runtime settings, loaded from environment (and an optional .env file).

Everything has a default that keeps Polymath fully runnable offline with the
deterministic mock backends, so nothing here is required to start.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="POLYMATH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    backend: str = "mock"  # "mock" | "litellm"
    strong_model: str = "anthropic/claude-opus-4-8"
    fast_model: str = "anthropic/claude-haiku-4-5-20251001"

    # Embeddings
    embed_backend: str = "mock"  # "mock" | "litellm"
    embed_model: str = "openai/text-embedding-3-small"
    embed_dim: int = 256

    # Qdrant — empty URL => in-memory (no Docker).
    qdrant_url: str = ""
    qdrant_collection: str = "polymath"

    # Web search (optional second retriever).
    tavily_api_key: str = ""

    # Orchestration guards.
    critic_max_iterations: int = 2
    retrieval_top_k: int = 5


def get_settings(**overrides) -> Settings:
    """Build a Settings instance, applying explicit overrides on top of env."""
    return Settings(**overrides)
