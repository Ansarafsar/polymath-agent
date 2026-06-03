"""Optional second retriever: web search via Tavily.

Without an API key it is silently disabled (returns []), so the pipeline runs
the same with or without web access.
"""

from __future__ import annotations

from polymath.retrieval.types import RetrievedChunk


class WebRetriever:
    def __init__(self, api_key: str = "", max_results: int = 3):
        self.api_key = api_key
        self.max_results = max_results

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not self.enabled:
            return []
        import httpx  # lazy import

        k = top_k or self.max_results
        try:
            resp = httpx.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key,
                    "query": query,
                    "max_results": k,
                    "search_depth": "basic",
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            # A flaky web retriever must never break the run.
            return []

        out: list[RetrievedChunk] = []
        for i, item in enumerate(data.get("results", [])[:k]):
            out.append(
                RetrievedChunk(
                    text=item.get("content", ""),
                    source=item.get("url", "web"),
                    score=float(item.get("score", 0.0)),
                    metadata={"title": item.get("title", ""), "rank": i},
                )
            )
        return out
