"""LangGraph state schema for a research run."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ResearchState(TypedDict, total=False):
    query: str
    sub_questions: list[str]
    # Flat, de-duplicated retrieved chunks (serialized as dicts for portability).
    context: list[dict[str, Any]]
    # Per-sub-question condensed notes (fast tier).
    notes: list[str]
    draft: str
    critique: str
    approved: bool
    critic_iterations: int
    report: str
    citations: list[dict[str, str]]
    # Append-only event log for streaming / inspection.
    events: Annotated[list[dict[str, Any]], operator.add]
