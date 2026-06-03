"""Runtime dependencies shared by all agent nodes."""

from __future__ import annotations

from dataclasses import dataclass

from polymath.config import Settings
from polymath.domains.schema import DomainConfig
from polymath.llm.base import LLMResponse
from polymath.llm.router import MoARouter
from polymath.logging_helper import StepLogger
from polymath.retrieval.retriever import Retriever


@dataclass
class Deps:
    settings: Settings
    domain: DomainConfig
    router: MoARouter
    retriever: Retriever
    logger: StepLogger

    def call(
        self, tier: str, step_name: str, system: str, prompt: str, **kw
    ) -> LLMResponse:
        """Run an LLM call on a tier, recording latency/tokens/cost."""
        client = self.router.for_tier(tier)
        with self.logger.step(step_name, model=client.model, tier=tier) as rec:
            resp = client.complete(prompt, system=system, **kw)
            rec.prompt_tokens = resp.prompt_tokens
            rec.completion_tokens = resp.completion_tokens
            rec.cost_usd = resp.cost_usd
        return resp
