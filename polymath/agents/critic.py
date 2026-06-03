"""Critic agent: challenge the draft (strong tier), with a capped revision loop."""

from __future__ import annotations

from typing import Callable

from polymath.agents.deps import Deps
from polymath.agents.state import ResearchState


def make_critic(deps: Deps) -> Callable[[ResearchState], dict]:
    max_iters = deps.settings.critic_max_iterations

    def critic(state: ResearchState) -> dict:
        draft = state.get("draft", "")
        iteration = state.get("critic_iterations", 0) + 1

        system = (
            f"You are {deps.domain.prompts.persona}. {deps.domain.prompts.critic}\n"
            "INTENT: critique"
        )
        resp = deps.call("strong", "critic", system, f"DRAFT:\n{draft}")
        text = resp.text

        # Approve on explicit APPROVE, or once the iteration cap is hit (no loops).
        approved = "APPROVE" in text.upper() or iteration >= max_iters

        return {
            "critique": "" if approved else text,
            "approved": approved,
            "critic_iterations": iteration,
            "events": [{"step": "critic", "tier": "strong",
                        "iteration": iteration, "approved": approved}],
        }

    return critic


def critic_router(state: ResearchState) -> str:
    """Conditional edge: revise (back to synthesizer) or finish (to citer)."""
    return "approved" if state.get("approved") else "revise"
