from polymath.pipeline import Pipeline, moa_cost_comparison


QUERY = "How can we reduce freight cost without hurting service levels?"


def test_multi_agent_run(pipeline):
    res = pipeline.run(QUERY)
    assert res.report
    assert "## Sources" in res.report
    assert len(res.sub_questions) >= 1
    assert res.citations
    assert res.metrics["total_cost_usd"] > 0
    assert res.metrics["steps"] >= 4  # planner + retriever(s) + synth + critic


def test_baseline_run(pipeline):
    res = pipeline.run_baseline(QUERY)
    assert res.report
    # Baseline uses only the strong tier.
    assert set(res.metrics["cost_by_tier"]) == {"strong"}


def test_moa_uses_both_tiers(pipeline):
    res = pipeline.run(QUERY)
    tiers = set(res.metrics["cost_by_tier"])
    assert "strong" in tiers and "fast" in tiers


def test_critic_iterations_capped(pipeline):
    res = pipeline.run(QUERY)
    # Find the max critic iteration recorded in events.
    iters = [e["iteration"] for e in res.events if e.get("step") == "critic"]
    assert iters
    assert max(iters) <= pipeline.settings.critic_max_iterations


def test_stream_event_order(pipeline):
    nodes = []
    done = None
    for ev in pipeline.stream(QUERY):
        if ev["type"] == "done":
            done = ev
        else:
            nodes.append(ev["node"])
    assert nodes[0] == "planner"
    assert "citer" in nodes
    assert done is not None and done["report"]


def test_domain_swap_changes_pipeline(settings):
    log = Pipeline.create("logistics", settings).run(QUERY)
    fin = Pipeline.create("finance", settings).run("Is this SaaS company a good investment?")
    assert log.report != fin.report


def test_moa_cost_comparison(settings):
    cmp = moa_cost_comparison("logistics", QUERY, settings)
    assert cmp["all_strong"]["total_cost_usd"] >= cmp["moa"]["total_cost_usd"]
    assert cmp["cost_reduction_pct"] >= 0
