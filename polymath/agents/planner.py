"""Planner agent: decompose the query into sub-questions (fast tier)."""

from __future__ import annotations

import re
from typing import Callable

from polymath.agents.deps import Deps
from polymath.agents.state import ResearchState

_NUMBER_PREFIX = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def _parse_sub_questions(text: str, fallback: str) -> list[str]:
    lines = [_NUMBER_PREFIX.sub("", ln).strip() for ln in text.splitlines()]
    subs = [ln for ln in lines if ln]
    return subs or [fallback]


def make_planner(deps: Deps) -> Callable[[ResearchState], dict]:
    def planner(state: ResearchState) -> dict:
        query = state["query"]
        system = (
            f"You are {deps.domain.prompts.persona}. {deps.domain.prompts.planner}\n"
            "INTENT: plan"
        )
        resp = deps.call("fast", "planner", system, f"QUERY: {query}")
        subs = _parse_sub_questions(resp.text, query)
        return {
            "sub_questions": subs,
            "events": [{"step": "planner", "tier": "fast", "sub_questions": subs}],
        }

    return planner
