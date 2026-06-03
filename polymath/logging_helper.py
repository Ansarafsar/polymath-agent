"""Lightweight per-step latency + token + cost logging.

No external observability tool. A StepLogger collects StepRecord rows; callers
wrap any unit of work in `logger.step(...)`. Used to produce the baseline-vs-MoA
numbers the README needs.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

_py_logger = logging.getLogger("polymath")
if not _py_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    _py_logger.addHandler(_handler)
    _py_logger.setLevel(logging.INFO)


@dataclass
class StepRecord:
    name: str
    model: str = ""
    tier: str = ""  # "strong" | "fast" | ""
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class StepLogger:
    """Collects step records and aggregates totals."""

    records: list[StepRecord] = field(default_factory=list)
    verbose: bool = True

    @contextmanager
    def step(self, name: str, model: str = "", tier: str = "") -> Iterator[StepRecord]:
        """Time a block of work. Mutate the yielded record to add token/cost data."""
        rec = StepRecord(name=name, model=model, tier=tier)
        start = time.perf_counter()
        try:
            yield rec
        finally:
            rec.latency_s = time.perf_counter() - start
            self.records.append(rec)
            if self.verbose:
                _py_logger.info(
                    "step=%s tier=%s model=%s %.3fs tokens=%d cost=$%.6f",
                    rec.name, rec.tier or "-", rec.model or "-",
                    rec.latency_s, rec.total_tokens, rec.cost_usd,
                )

    # --- aggregates ---
    @property
    def total_latency_s(self) -> float:
        return sum(r.latency_s for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.records)

    def cost_by_tier(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in self.records:
            out[r.tier or "untiered"] = out.get(r.tier or "untiered", 0.0) + r.cost_usd
        return out

    def summary(self) -> dict:
        return {
            "steps": len(self.records),
            "total_latency_s": round(self.total_latency_s, 4),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_by_tier": {k: round(v, 6) for k, v in self.cost_by_tier().items()},
        }
