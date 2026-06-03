"""Citer: attach sources to the approved draft (deterministic, no LLM).

Doing this in code rather than via the LLM guarantees citations always match
the actually-retrieved sources — no hallucinated references.
"""

from __future__ import annotations

from typing import Callable

from polymath.agents.deps import Deps
from polymath.agents.state import ResearchState


def make_citer(deps: Deps) -> Callable[[ResearchState], dict]:
    def citer(state: ResearchState) -> dict:
        draft = state.get("draft", "").rstrip()
        context = state.get("context", [])

        # Unique sources, ranked by best (highest) chunk score.
        best: dict[str, float] = {}
        for c in context:
            src = c.get("source", "unknown")
            best[src] = max(best.get(src, 0.0), float(c.get("score", 0.0)))
        ordered = sorted(best, key=lambda s: best[s], reverse=True)
        citations = [{"index": str(i + 1), "source": s} for i, s in enumerate(ordered)]

        # Drop an empty trailing "## Sources" heading from the template, if any.
        for marker in ("## Sources", "## SOURCES"):
            if draft.endswith(marker):
                draft = draft[: -len(marker)].rstrip()

        lines = [draft, "", "## Sources"]
        if ordered:
            lines += [f"{i + 1}. {s}" for i, s in enumerate(ordered)]
        else:
            lines.append("No sources retrieved.")
        report = "\n".join(lines)

        return {
            "report": report,
            "citations": citations,
            "events": [{"step": "citer", "tier": "-", "sources": len(ordered)}],
        }

    return citer
