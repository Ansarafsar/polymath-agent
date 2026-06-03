"""Phase 1 single-agent baseline: naive retrieve -> one LLM call -> report.

This is the reference the multi-agent graph is benchmarked against. It uses the
strong model only and no critic loop, so the comparison is honest.
"""

from __future__ import annotations

from polymath.agents.deps import Deps


def run_baseline(deps: Deps, query: str) -> dict:
    rp = deps.domain.retrieval
    chunks = deps.retriever.retrieve(
        query, top_k=rp.top_k, rerank=rp.rerank, use_web=rp.use_web
    )
    context = "\n\n".join(c.text for c in chunks) or "(no context found)"

    system = (
        f"You are {deps.domain.prompts.persona}. {deps.domain.prompts.synthesizer}\n"
        "INTENT: answer"
    )
    resp = deps.call(
        "strong", "baseline", system, f"QUERY: {query}\n\nCONTEXT:\n{context}",
        max_tokens=2048,
    )

    sources = sorted({c.source for c in chunks})
    report = resp.text.rstrip()
    if sources:
        report += "\n\n## Sources\n" + "\n".join(
            f"{i + 1}. {s}" for i, s in enumerate(sources)
        )
    return {
        "query": query,
        "report": report,
        "context": [{"text": c.text, "source": c.source, "score": c.score} for c in chunks],
        "citations": [{"index": str(i + 1), "source": s} for i, s in enumerate(sources)],
    }
