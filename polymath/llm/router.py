"""Mixture-of-Agents tier router.

Holds two clients — a strong model (synthesis + critique) and a fast/cheap model
(planning + retrieval summaries). Agents ask the router for a tier; swapping to
all-strong (for the cost comparison) is a one-flag change.
"""

from __future__ import annotations

from polymath.config import Settings
from polymath.llm.base import LLMClient
from polymath.llm.factory import build_llm


class MoARouter:
    def __init__(self, strong: LLMClient, fast: LLMClient):
        self.strong = strong
        self.fast = fast

    @classmethod
    def from_settings(cls, settings: Settings, *, all_strong: bool = False) -> "MoARouter":
        strong = build_llm(settings, settings.strong_model, tier="strong")
        if all_strong:
            # Baseline for the MoA cost comparison: route everything to strong.
            fast = build_llm(settings, settings.strong_model, tier="strong")
        else:
            fast = build_llm(settings, settings.fast_model, tier="fast")
        return cls(strong=strong, fast=fast)

    def for_tier(self, tier: str) -> LLMClient:
        if tier == "strong":
            return self.strong
        if tier == "fast":
            return self.fast
        raise ValueError(f"Unknown tier: {tier!r}")
