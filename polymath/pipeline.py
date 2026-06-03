"""End-to-end pipeline: wire settings + domain + LLM + retrieval into runs.

Public surface:
    Pipeline.create(domain=...) -> Pipeline
    pipeline.run(query)          -> ResearchResult   (multi-agent graph)
    pipeline.run_baseline(query) -> ResearchResult   (Phase 1 single-agent)
    pipeline.stream(query)       -> Iterator[event]   (for SSE)
    moa_cost_comparison(domain, query) -> dict        (MoA vs all-strong)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from polymath.agents.baseline import run_baseline
from polymath.agents.deps import Deps
from polymath.agents.graph import build_graph, initial_state
from polymath.config import Settings, get_settings
from polymath.domains.loader import load_corpus, load_domain
from polymath.domains.schema import DomainConfig
from polymath.llm.router import MoARouter
from polymath.logging_helper import StepLogger
from polymath.retrieval.retriever import Retriever


@dataclass
class ResearchResult:
    query: str
    report: str
    citations: list[dict[str, str]] = field(default_factory=list)
    sub_questions: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        domain: DomainConfig,
        router: MoARouter,
        retriever: Retriever,
    ):
        self.settings = settings
        self.domain = domain
        self.router = router
        self.retriever = retriever

    @classmethod
    def create(
        cls,
        domain: str | DomainConfig,
        settings: Settings | None = None,
        *,
        all_strong: bool = False,
        ingest: bool = True,
    ) -> "Pipeline":
        settings = settings or get_settings()
        dom = domain if isinstance(domain, DomainConfig) else load_domain(domain)
        router = MoARouter.from_settings(settings, all_strong=all_strong)
        retriever = Retriever.from_settings(settings)
        if ingest and dom.corpus_path:
            docs = load_corpus(dom.corpus_path)
            retriever.ingest(
                docs,
                chunk_size=dom.retrieval.chunk_size,
                overlap=dom.retrieval.overlap,
            )
        return cls(settings, dom, router, retriever)

    def _deps(self, logger: StepLogger) -> Deps:
        return Deps(
            settings=self.settings,
            domain=self.domain,
            router=self.router,
            retriever=self.retriever,
            logger=logger,
        )

    # --- runs ---
    def run(self, query: str) -> ResearchResult:
        logger = StepLogger(verbose=False)
        graph = build_graph(self._deps(logger))
        final = graph.invoke(initial_state(query))
        return ResearchResult(
            query=query,
            report=final.get("report", ""),
            citations=final.get("citations", []),
            sub_questions=final.get("sub_questions", []),
            metrics=logger.summary(),
            events=final.get("events", []),
        )

    def run_baseline(self, query: str) -> ResearchResult:
        logger = StepLogger(verbose=False)
        out = run_baseline(self._deps(logger), query)
        return ResearchResult(
            query=query,
            report=out["report"],
            citations=out["citations"],
            metrics=logger.summary(),
        )

    def stream(self, query: str) -> Iterator[dict[str, Any]]:
        """Yield events as each agent node completes (drives SSE)."""
        logger = StepLogger(verbose=False)
        graph = build_graph(self._deps(logger))
        acc: dict[str, Any] = {}
        for update in graph.stream(initial_state(query), stream_mode="updates"):
            for node, partial in update.items():
                acc.update({k: v for k, v in partial.items() if k != "events"})
                for ev in partial.get("events", []):
                    yield {"type": "step", "node": node, **ev}
        yield {
            "type": "done",
            "report": acc.get("report", ""),
            "citations": acc.get("citations", []),
            "metrics": logger.summary(),
        }


def moa_cost_comparison(domain: str | DomainConfig, query: str,
                        settings: Settings | None = None) -> dict:
    """Run the graph with MoA routing vs all-strong; return both cost summaries."""
    settings = settings or get_settings()
    moa = Pipeline.create(domain, settings, all_strong=False).run(query)
    allstrong = Pipeline.create(domain, settings, all_strong=True).run(query)
    moa_cost = moa.metrics["total_cost_usd"]
    strong_cost = allstrong.metrics["total_cost_usd"]
    reduction = 0.0 if strong_cost == 0 else (strong_cost - moa_cost) / strong_cost
    return {
        "moa": moa.metrics,
        "all_strong": allstrong.metrics,
        "cost_reduction_pct": round(reduction * 100, 1),
    }
