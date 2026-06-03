from polymath.llm.base import cost_usd, estimate_tokens, price_for
from polymath.llm.mock import MockLLM
from polymath.llm.router import MoARouter


def test_mock_intents():
    llm = MockLLM(model="anthropic/claude-opus-4-8", tier="strong")
    plan = llm.complete("QUERY: freight", system="INTENT: plan")
    assert len(plan.text.splitlines()) == 3

    crit = llm.complete("DRAFT: x", system="INTENT: critique")
    assert "APPROVE" in crit.text.upper()

    syn = llm.complete("QUERY: freight", system="INTENT: synthesize")
    assert syn.text.startswith("# Report")


def test_mock_usage_and_cost():
    llm = MockLLM(model="anthropic/claude-opus-4-8", tier="strong")
    r = llm.complete("QUERY: a longer query about freight costs", system="INTENT: answer")
    assert r.prompt_tokens > 0 and r.completion_tokens > 0
    assert r.cost_usd > 0
    assert r.model == "anthropic/claude-opus-4-8"


def test_strong_costs_more_than_fast():
    # Same tokens, strong model is pricier per the price table.
    strong = cost_usd("anthropic/claude-opus-4-8", 1000, 1000)
    fast = cost_usd("anthropic/claude-haiku-4-5-20251001", 1000, 1000)
    assert strong > fast


def test_router_tiers(settings):
    r = MoARouter.from_settings(settings)
    assert r.for_tier("strong").model == settings.strong_model
    assert r.for_tier("fast").model == settings.fast_model


def test_router_all_strong(settings):
    r = MoARouter.from_settings(settings, all_strong=True)
    assert r.for_tier("fast").model == settings.strong_model


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("one two three") > 0
    assert price_for("unknown/model") == (5.0, 15.0)
