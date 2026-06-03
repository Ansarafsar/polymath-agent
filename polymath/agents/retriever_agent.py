"""Retriever agent: RAG per sub-question, then condense notes (fast tier)."""

from __future__ import annotations

from typing import Callable

from polymath.agents.deps import Deps
from polymath.agents.state import ResearchState


def make_retriever(deps: Deps) -> Callable[[ResearchState], dict]:
    rp = deps.domain.retrieval

    def retriever(state: ResearchState) -> dict:
        subs = state.get("sub_questions") or [state["query"]]
        seen: set[str] = set()
        context: list[dict] = []
        notes: list[str] = []

        for sub in subs:
            chunks = deps.retriever.retrieve(
                sub, top_k=rp.top_k, rerank=rp.rerank, use_web=rp.use_web
            )
            for c in chunks:
                key = c.text[:120]
                if key in seen:
                    continue
                seen.add(key)
                context.append(
                    {"text": c.text, "source": c.source, "score": round(c.score, 4)}
                )

            # Condense this sub-question's evidence with the fast tier (MoA).
            joined = "\n\n".join(c.text for c in chunks) or "(no context found)"
            system = (
                f"You are {deps.domain.prompts.persona}. Summarize the context "
                "into 1-2 sentences answering the sub-question.\nINTENT: summarize"
            )
            resp = deps.call(
                "fast",
                "retriever.summarize",
                system,
                f"QUERY: {sub}\n\nCONTEXT:\n{joined}",
            )
            notes.append(f"{sub}\n{resp.text.strip()}")

        return {
            "context": context,
            "notes": notes,
            "events": [
                {"step": "retriever", "tier": "fast", "chunks": len(context),
                 "sub_questions": len(subs)}
            ],
        }

    return retriever
