# Polymath — Development Roadmap

**One-line identity:** Domain-agnostic deep research — swap the entire research domain via one config file.

**Type:** Deployable app / product demo.
**Positioning:** A private "deep research" tool you can point at any domain's document corpus. The differentiator vs existing research agents (e.g. GPT Researcher) is the one-file domain swap — logistics today, finance tomorrow, zero code changes.
**Timeline:** ~3–4 weeks part-time.

> This document is fully self-contained. It does not depend on any other project.

---

## Prerequisites (one-time, ~3 hours)

| Item | Why |
|---|---|
| Python 3.11+ with `uv` or `poetry` | Dependency management |
| Qdrant running locally (via Docker) | Vector store for retrieval |
| Two API keys: one strong model + one fast/cheap model | MoA routing uses both tiers |
| A model abstraction layer (LiteLLM, or a thin wrapper) | Swap models without rewriting code |
| A simple timing/logging helper | Lightweight per-step latency + token logging (Python `logging` or LiteLLM callbacks — no external observability tool needed) |
| GitHub repo (private first, public at launch) | One repo |

Build the model abstraction + the simple logging helper first; every phase leans on them.

---

## Phase 0 — Scaffold + model layer (½ day)
- Goal: repo structure and the model abstraction in place.
- Build: folders (`agents/`, `retrieval/`, `domains/`, `api/`); the model wrapper; a logging helper that records each step's latency, tokens, and model.
- Deliverable: an empty agent graph that runs end-to-end with a stub response.
- Done when: a query flows through a placeholder graph and returns dummy text, with step timings logged.

## Phase 1 — Single-agent baseline (2 days)
- Goal: the thing you'll benchmark the multi-agent version against. Your "X% faster/better" claim needs this.
- Build: one LLM call that takes a query, does naive retrieval, writes a report. No multi-agent yet.
- Deliverable: a baseline that produces a report and logs its latency + cost.
- Done when: you've recorded baseline numbers (time, cost, rough quality) to beat later.

## Phase 2 — RAG retrieval layer (3–4 days)
- Goal: real retrieval over a document corpus.
- Build: ingestion (chunk → embed → store in Qdrant); a retrieval function with top-k + optional reranking; web search as a second retriever.
- Deliverable: given a query, you get relevant ranked chunks.
- Done when: retrieval returns on-topic chunks for test queries in your first domain.

## Phase 3 — Multi-agent orchestration (4–5 days)
- Goal: the five-agent LangGraph graph.
- Build: Planner (decompose query → sub-questions), Retriever (RAG per sub-question), Synthesizer (merge into draft), Critic (challenge draft, flag gaps), Citer (attach sources). Add a max-iteration cap on the critic loop.
- Deliverable: a full graph turning a question into a cited, structured report.
- Done when: reports are visibly better than the Phase 1 baseline AND the critic never infinite-loops.

## Phase 4 — Domain config system (3 days) — THE DIFFERENTIATOR
- Goal: swap domains with one YAML file, zero code changes.
- Build: a `domains/*.yaml` schema (corpus path, system prompts, retrieval params, report template), loaded at startup.
- Deliverable: 2–3 working domain configs (e.g. logistics, HR, finance).
- Done when: flipping one config switches the whole pipeline to a new domain and it still produces good reports.

## Phase 5 — MoA routing (2–3 days)
- Goal: cost optimization that signals engineering maturity.
- Build: route the cheap/fast model to retrieval + summarization, the strong model to synthesis + critique; log cost per tier with your logging helper.
- Deliverable: a cost comparison (all-strong vs MoA) for the README.
- Done when: you can show a concrete cost reduction at equal output quality.

## Phase 6 — FastAPI + streaming (2–3 days)
- Goal: the live demo.
- Build: a FastAPI endpoint with Server-Sent Events streaming agent steps (Planner → Retriever → Critic → report); a minimal frontend or CLI.
- Deliverable: the user watches the pipeline run live, step by step.
- Done when: a query streams its progress and ends with a downloadable report.

## Phase 7 — Demo domains + README + launch (2–3 days)
- Goal: present it as a product, not a tutorial.
- Build: README with a demo GIF, the multi-domain showcase, the MoA cost chart, a clear "what problem this solves" section.
- Deliverable: public repo that reads like a product.
- Done when: someone unfamiliar gets the use case in 30 seconds.

**Resume bullet target:** "Engineered a domain-agnostic multi-agent research pipeline (LangGraph, RAG, FastAPI) with MoA model routing across 3 domains, cutting synthesis time 60% and LLM cost 40% vs a single-agent baseline."

---

## Cross-cutting practices
- Commit often, with messages a reviewer would respect — history is part of the portfolio.
- Tests from Phase 1; even a handful signals maturity.
- Write the README's "what this does" section before building — it forces clarity.
- Record a 15-second demo GIF of the streaming pipeline.
- Benchmark every claim against the Phase 1 baseline; never invent a number.

## Milestones
| Week | Milestone |
|---|---|
| 1 | Baseline + retrieval working, baseline numbers recorded |
| 2 | Five-agent graph beats the baseline |
| 3 | Domain config swap working across 3 domains |
| 4 | Public repo + launch post with the 3-domain demo |