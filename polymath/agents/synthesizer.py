"""Synthesizer agent: merge notes + context into a draft report (strong tier)."""

from __future__ import annotations

from typing import Callable

from polymath.agents.deps import Deps
from polymath.agents.state import ResearchState


def make_synthesizer(deps: Deps) -> Callable[[ResearchState], dict]:
    def synthesizer(state: ResearchState) -> dict:
        query = state["query"]
        notes = "\n\n".join(state.get("notes", []))
        context = "\n\n".join(c["text"] for c in state.get("context", []))
        prior_critique = state.get("critique", "")

        template = deps.domain.report_template.format(title=query)
        system = (
            f"You are {deps.domain.prompts.persona}. {deps.domain.prompts.synthesizer}\n"
            f"Follow this report template:\n{template}\n"
            "INTENT: synthesize"
        )
        prompt = f"QUERY: {query}\n\nSUB-QUESTION NOTES:\n{notes}\n\nCONTEXT:\n{context}"
        if prior_critique:
            prompt += (
                f"\n\nREVISE the draft to address this critique:\n{prior_critique}"
            )

        resp = deps.call("strong", "synthesizer", system, prompt, max_tokens=2048)
        return {
            "draft": resp.text,
            "events": [{"step": "synthesizer", "tier": "strong",
                        "revision": bool(prior_critique)}],
        }

    return synthesizer
