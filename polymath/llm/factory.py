"""Build a concrete LLMClient for a given model + tier from settings."""

from __future__ import annotations

from polymath.config import Settings
from polymath.llm.base import LLMClient


def build_llm(settings: Settings, model: str, tier: str = "") -> LLMClient:
    if settings.backend == "mock":
        from polymath.llm.mock import MockLLM

        return MockLLM(model=model, tier=tier)
    if settings.backend == "litellm":
        from polymath.llm.litellm_backend import LiteLLMClient

        return LiteLLMClient(model=model, tier=tier)
    raise ValueError(f"Unknown POLYMATH_BACKEND: {settings.backend!r}")
