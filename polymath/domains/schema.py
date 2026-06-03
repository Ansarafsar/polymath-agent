"""Domain config schema (pydantic). One YAML => the whole pipeline reconfigured.

Every field has a default, so a minimal domain file only needs `name` and a
`corpus_path`. The agents read prompts, retrieval params, and the report
template straight off this object — no code branches per domain.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class DomainPrompts(BaseModel):
    persona: str = "an expert research analyst"
    planner: str = (
        "Decompose the research question into 3 focused, non-overlapping "
        "sub-questions, one per line."
    )
    synthesizer: str = (
        "Write a clear, well-structured report grounded strictly in the provided "
        "context. Do not invent facts."
    )
    critic: str = (
        "Critically review the draft for unsupported claims, missing angles, and "
        "logical gaps. If it is solid, reply APPROVE."
    )


class RetrievalParams(BaseModel):
    top_k: int = 5
    chunk_size: int = 200
    overlap: int = 40
    rerank: bool = True
    use_web: bool = False


class DomainConfig(BaseModel):
    name: str
    description: str = ""
    corpus_path: str = ""
    prompts: DomainPrompts = Field(default_factory=DomainPrompts)
    retrieval: RetrievalParams = Field(default_factory=RetrievalParams)
    report_template: str = (
        "# {title}\n\n## Summary\n\n## Findings\n\n## Recommendations\n\n## Sources\n"
    )
