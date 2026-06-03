<div align="center">

# 🧠 Polymath

### Domain-agnostic deep research — swap the entire research domain with one config file.

A private, multi-agent "deep research" pipeline you can point at **any** document corpus.
Logistics today, finance tomorrow — **one YAML file, zero code changes.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-35%20passing-brightgreen.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Built with LangGraph](https://img.shields.io/badge/built%20with-LangGraph-ff69b4.svg)](https://github.com/langchain-ai/langgraph)

</div>

---

## What is this?

Most research agents are hard-wired to a single domain. **Polymath's one differentiator is the one-file domain swap** — the corpus path, agent prompts, retrieval parameters, and report template all live in a single `domains/configs/<name>.yaml`. The agent code never branches per domain, so adding a new research vertical is a config change, not a code change.

```bash
# Logistics
polymath run --domain logistics --query "How do we cut freight cost without hurting service levels?"

# Finance — same pipeline, same code, different YAML
polymath run --domain finance   --query "Is this SaaS company a good investment?"
```

## Highlights

- 🔀 **One-file domain swap** — logistics, HR, finance ship as samples; add your own in minutes.
- 🤖 **Five-agent pipeline** on LangGraph: Planner → Retriever → Synthesizer → Critic → Citer.
- 🧬 **Mixture-of-Agents (MoA) routing** — a cheap/fast model handles planning + retrieval, a strong model handles synthesis + critique. Cut cost without cutting quality.
- 📚 **Real RAG** — chunk → embed → Qdrant → top-k + keyword rerank, with an optional web second-retriever.
- 🔒 **No hallucinated citations** — the Citer attaches sources deterministically in code, so references always match what was actually retrieved.
- ♾️ **No infinite loops** — the Critic ↔ Synthesizer revision loop is hard-capped.
- 🔌 **Runs with zero keys** — deterministic mock LLM/embeddings + in-memory Qdrant. The whole pipeline and the full test suite run offline. Flip to real models via `.env` when ready.
- 📡 **Live streaming demo** — FastAPI + Server-Sent Events show each agent step in real time.

## Architecture

```
        ┌─────────┐    ┌───────────┐    ┌──────────────┐    ┌────────┐    ┌───────┐
query ─▶│ Planner │─▶ │ Retriever │─▶ │ Synthesizer  │─▶ │ Critic │─▶ │ Citer │─▶ report
        └─────────┘    └───────────┘    └──────────────┘    └───┬────┘    └───────┘
          (fast)        (fast, RAG)        (strong)         (strong)
                                                ▲                │
                                                └──── revise ────┘
                                                   (loop capped)
```

| Agent | Tier | Responsibility |
|-------|------|----------------|
| **Planner** | fast | Decompose the query into focused sub-questions. |
| **Retriever** | fast | RAG per sub-question; condense evidence into notes. |
| **Synthesizer** | strong | Merge notes + context into a grounded draft report. |
| **Critic** | strong | Challenge the draft, flag gaps; approve or request a revision (**capped**). |
| **Citer** | — | Attach the real retrieved sources (deterministic — no LLM, no hallucination). |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+. **No API keys needed** to try it.

```bash
git clone <your-repo-url> polymath && cd polymath
uv sync --extra dev                  # install everything

uv run pytest                        # 35 tests, fully offline
uv run polymath domains              # list available domains

# Run a research query (multi-agent)
uv run polymath run --domain logistics --query "How do we cut freight cost without hurting service?"

# Watch the agents work, step by step
uv run polymath stream --domain finance --query "Is this SaaS company a good investment?"

# MoA vs all-strong cost comparison
uv run polymath compare --domain logistics --query "How do we cut freight cost?"

# Live web demo with SSE streaming → http://localhost:8000
uv run uvicorn polymath.api.app:app --reload
```

### Example output

```text
$ uv run polymath compare --domain logistics --query "How do we cut freight cost?"
{
  "moa":        { "total_cost_usd": 0.014614, "cost_by_tier": { "fast": 0.0015, "strong": 0.0131 } },
  "all_strong": { "total_cost_usd": 0.036300, "cost_by_tier": { "fast": 0.0232, "strong": 0.0131 } },
  "cost_reduction_pct": 59.7
}
```

> Numbers above come from the deterministic mock backend (illustrative). Run with real models to measure your own.

## Add your own domain

No code required:

1. Drop a `.txt` / `.md` corpus into `polymath/domains/corpora/<name>/`.
2. Copy an existing config in `polymath/domains/configs/` to `<name>.yaml` and edit the prompts, retrieval params, and report template.
3. `polymath run --domain <name> --query "..."`.

A minimal domain config is just:

```yaml
name: biotech
corpus_path: ../corpora/biotech
# everything else (prompts, retrieval, report template) falls back to sensible defaults
```

## Going live (real models)

```bash
cp .env.example .env
# set POLYMATH_BACKEND=litellm and add your provider key(s)
```

Polymath uses [LiteLLM](https://github.com/BerriAI/litellm), so any supported provider works via a model string (`anthropic/...`, `openai/...`, etc.). For a persistent vector store instead of in-memory:

```bash
docker compose up -d                 # starts Qdrant
# then set POLYMATH_QDRANT_URL=http://localhost:6333 in .env
```

### Configuration

All settings are environment variables (prefix `POLYMATH_`), loadable from `.env`:

| Variable | Default | Meaning |
|----------|---------|---------|
| `POLYMATH_BACKEND` | `mock` | LLM backend: `mock` or `litellm` |
| `POLYMATH_STRONG_MODEL` | `anthropic/claude-opus-4-8` | Strong tier (synthesis + critique) |
| `POLYMATH_FAST_MODEL` | `anthropic/claude-haiku-4-5-20251001` | Fast tier (planning + retrieval) |
| `POLYMATH_EMBED_BACKEND` | `mock` | Embeddings: `mock` or `litellm` |
| `POLYMATH_QDRANT_URL` | *(empty)* | Empty → in-memory; otherwise a Qdrant server URL |
| `POLYMATH_RETRIEVAL_TOP_K` | `5` | Default chunks retrieved per query |
| `POLYMATH_CRITIC_MAX_ITERATIONS` | `2` | Hard cap on the critic revision loop |

## Project layout

```
polymath/
├── llm/          # model abstraction + MoA tier router (mock / litellm backends)
├── retrieval/    # chunking, embeddings, Qdrant store, retriever, web search
├── domains/      # YAML schema + loader + sample configs and corpora
├── agents/       # planner, retriever, synthesizer, critic, citer, graph, baseline
├── api/          # FastAPI + SSE + minimal HTML demo client
├── pipeline.py   # end-to-end wiring, ResearchResult, MoA cost comparison
└── cli.py        # the `polymath` command
tests/            # offline, deterministic test suite
```

## Testing

```bash
uv run pytest -q
```

The suite is fully offline and deterministic — mock LLM/embedding backends and an in-memory Qdrant, with test settings isolated from any local `.env`. It covers chunking, embeddings, retrieval relevance, the MoA router, domain loading, the full agent graph, the critic loop cap (proven to terminate even when the critic *never* approves), streaming, and the API.

## How it maps to the roadmap

| Phase | Status |
|-------|--------|
| 0 — Scaffold + model layer | ✅ |
| 1 — Single-agent baseline | ✅ `agents/baseline.py` |
| 2 — RAG retrieval layer | ✅ `retrieval/` |
| 3 — Multi-agent orchestration | ✅ `agents/graph.py` (capped critic) |
| 4 — Domain config system | ✅ `domains/` (3 sample domains) |
| 5 — MoA routing | ✅ `llm/router.py` + `compare` |
| 6 — FastAPI + streaming | ✅ `api/app.py` |
| 7 — Demo domains + README | ✅ |

## Tech stack

LangGraph · LiteLLM · Qdrant · FastAPI · SSE · Pydantic · pytest · uv

## License

MIT — see [LICENSE](LICENSE).
