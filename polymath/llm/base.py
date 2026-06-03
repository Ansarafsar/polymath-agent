"""Core LLM interface, token estimation, and a synthetic price table.

The price table is used for cost accounting in BOTH the mock and real backends,
so the MoA cost comparison (Phase 5) is meaningful even offline.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

# Approx USD per 1M tokens (input, output). Used for cost accounting.
# Values are deliberately rough; the point is relative strong-vs-fast cost.
PRICES: dict[str, tuple[float, float]] = {
    "anthropic/claude-opus-4-8": (15.0, 75.0),
    "anthropic/claude-haiku-4-5-20251001": (1.0, 5.0),
    "openai/gpt-4o": (2.5, 10.0),
    "openai/gpt-4o-mini": (0.15, 0.6),
}
_DEFAULT_PRICE = (5.0, 15.0)


def price_for(model: str) -> tuple[float, float]:
    return PRICES.get(model, _DEFAULT_PRICE)


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate (~0.75 words/token heuristic)."""
    if not text:
        return 0
    return max(1, int(len(text.split()) / 0.75))


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = price_for(model)
    return (prompt_tokens * pin + completion_tokens * pout) / 1_000_000


@dataclass
class LLMResponse:
    text: str
    model: str
    tier: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class LLMClient(abc.ABC):
    """A single concrete model (one tier). MoA routing lives in MoARouter."""

    def __init__(self, model: str, tier: str = ""):
        self.model = model
        self.tier = tier

    @abc.abstractmethod
    def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        ...
