"""Real LLM backend via LiteLLM (unified API across providers).

Imported lazily so the package works without litellm installed / configured.
"""

from __future__ import annotations

from polymath.llm.base import LLMClient, LLMResponse, cost_usd, estimate_tokens


class LiteLLMClient(LLMClient):
    def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        import litellm  # lazy import

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = litellm.completion(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = resp.choices[0].message.content or ""

        usage = getattr(resp, "usage", None)
        if usage is not None:
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
        else:
            pt = estimate_tokens(system + prompt)
            ct = estimate_tokens(text)

        return LLMResponse(
            text=text,
            model=self.model,
            tier=self.tier,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=cost_usd(self.model, pt, ct),
        )
