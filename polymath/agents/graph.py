"""Assemble the five-agent LangGraph.

planner -> retriever -> synthesizer -> critic -> {revise->synthesizer | citer} -> END

The critic->synthesizer revision loop is bounded by Settings.critic_max_iterations
(the critic force-approves at the cap), so it can never infinite-loop.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from polymath.agents.citer import make_citer
from polymath.agents.critic import critic_router, make_critic
from polymath.agents.deps import Deps
from polymath.agents.planner import make_planner
from polymath.agents.retriever_agent import make_retriever
from polymath.agents.state import ResearchState
from polymath.agents.synthesizer import make_synthesizer


def build_graph(deps: Deps):
    g = StateGraph(ResearchState)
    g.add_node("planner", make_planner(deps))
    g.add_node("retriever", make_retriever(deps))
    g.add_node("synthesizer", make_synthesizer(deps))
    g.add_node("critic", make_critic(deps))
    g.add_node("citer", make_citer(deps))

    g.add_edge(START, "planner")
    g.add_edge("planner", "retriever")
    g.add_edge("retriever", "synthesizer")
    g.add_edge("synthesizer", "critic")
    g.add_conditional_edges(
        "critic", critic_router, {"revise": "synthesizer", "approved": "citer"}
    )
    g.add_edge("citer", END)
    return g.compile()


def initial_state(query: str) -> ResearchState:
    return {"query": query, "critic_iterations": 0, "events": []}


def run_graph(deps: Deps, query: str) -> ResearchState:
    graph = build_graph(deps)
    return graph.invoke(initial_state(query))
