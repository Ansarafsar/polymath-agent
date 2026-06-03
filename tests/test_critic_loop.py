"""Prove the critic->synthesizer loop terminates even if the critic NEVER approves."""

from polymath.agents.deps import Deps
from polymath.agents.graph import build_graph, initial_state
from polymath.llm.base import LLMClient, LLMResponse, cost_usd, estimate_tokens
from polymath.llm.router import MoARouter
from polymath.logging_helper import StepLogger
from polymath.domains.loader import load_domain


class NeverApproveLLM(LLMClient):
    """Strong model that keeps demanding revision; fast model still plans/answers."""

    def complete(self, prompt, *, system="", temperature=0.2, max_tokens=1024):
        if "INTENT: plan" in system:
            text = "sub one\nsub two"
        elif "INTENT: critique" in system:
            text = "Still missing analysis. REVISE."  # never APPROVE
        else:
            text = "draft body text"
        pt, ct = estimate_tokens(prompt), estimate_tokens(text)
        return LLMResponse(text=text, model=self.model, tier=self.tier,
                           prompt_tokens=pt, completion_tokens=ct,
                           cost_usd=cost_usd(self.model, pt, ct))


def test_loop_force_approves_at_cap(settings, monkeypatch):
    from polymath.retrieval.retriever import Retriever

    domain = load_domain("logistics")
    strong = NeverApproveLLM(model=settings.strong_model, tier="strong")
    fast = NeverApproveLLM(model=settings.fast_model, tier="fast")
    router = MoARouter(strong=strong, fast=fast)
    logger = StepLogger(verbose=False)
    deps = Deps(settings=settings, domain=domain, router=router,
                retriever=Retriever.from_settings(settings), logger=logger)

    graph = build_graph(deps)
    final = graph.invoke(initial_state("anything"))

    assert final["approved"] is True
    assert final["critic_iterations"] == settings.critic_max_iterations
    assert final["report"]
