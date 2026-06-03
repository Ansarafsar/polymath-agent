"""Deterministic, offline LLM backend.

Produces stable, structured output keyed off an `INTENT: <name>` marker that
agents place in their system prompt. Real backends ignore the marker, so the
same agent code drives both. This is what the test suite runs against — no
network, no keys, fully reproducible.
"""

from __future__ import annotations

import re

from polymath.llm.base import LLMClient, LLMResponse, cost_usd, estimate_tokens

_INTENT_RE = re.compile(r"INTENT:\s*(\w+)", re.IGNORECASE)
_QUERY_RE = re.compile(r"QUERY:\s*(.+)", re.IGNORECASE)


def _intent(system: str, prompt: str) -> str:
    m = _INTENT_RE.search(system) or _INTENT_RE.search(prompt)
    return m.group(1).lower() if m else "answer"


def _extract_query(prompt: str) -> str:
    m = _QUERY_RE.search(prompt)
    if m:
        return m.group(1).strip()
    return prompt.strip().splitlines()[0][:160] if prompt.strip() else "the topic"


class MockLLM(LLMClient):
    """Deterministic backend. Same interface as the real one."""

    def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        intent = _intent(system, prompt)
        text = self._generate(intent, prompt)
        pt = estimate_tokens(system + "\n" + prompt)
        ct = estimate_tokens(text)
        return LLMResponse(
            text=text,
            model=self.model,
            tier=self.tier,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=cost_usd(self.model, pt, ct),
        )

    def _generate(self, intent: str, prompt: str) -> str:
        query = _extract_query(prompt)
        if intent == "plan":
            return (
                f"What is the current state of {query}?\n"
                f"What are the key drivers and constraints affecting {query}?\n"
                f"What does the evidence recommend regarding {query}?"
            )
        if intent == "summarize":
            return f"Summary: the retrieved context is relevant to '{query}'."
        if intent == "synthesize":
            return (
                f"# Report: {query}\n\n"
                f"Based on the retrieved evidence, the findings on '{query}' are "
                f"consistent and point to a clear direction. Key points follow from "
                f"the sub-question analysis and the supporting context."
            )
        if intent == "critique":
            # Deterministic approval keeps the mock loop terminating on pass 1.
            return "Coverage looks adequate; no critical gaps. APPROVE"
        if intent == "cite":
            return prompt  # citer post-processes deterministically itself
        # baseline / default
        return (
            f"# Report: {query}\n\n"
            f"This is a baseline single-pass answer for '{query}' drawn from the "
            f"provided context."
        )
