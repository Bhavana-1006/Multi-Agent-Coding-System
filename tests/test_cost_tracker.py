import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pytest
from utils.cost_tracker import CostTracker, COST_PER_1K_TOKENS


def test_estimate_cost_providers():
    tracker = CostTracker()

    # Groq free tier -> 0.0 USD
    cost_groq = tracker.estimate_cost(prompt_tokens=1000, completion_tokens=1000, provider="groq")
    assert cost_groq == 0.0

    # Gemini: input 0.000125/1k, output 0.000375/1k
    # 2000 prompt, 1000 completion = 2*0.000125 + 1*0.000375 = 0.00025 + 0.000375 = 0.000625
    cost_gemini = tracker.estimate_cost(prompt_tokens=2000, completion_tokens=1000, provider="gemini")
    assert pytest.approx(cost_gemini, rel=1e-4) == 0.000625

    # GPT-4o: input 0.005/1k, output 0.015/1k
    # 1000 prompt, 1000 completion = 0.005 + 0.015 = 0.02
    cost_gpt4o = tracker.estimate_cost(prompt_tokens=1000, completion_tokens=1000, provider="openai_gpt4o")
    assert pytest.approx(cost_gpt4o, rel=1e-4) == 0.02


def test_record_call_and_episode_summary():
    tracker = CostTracker(default_provider="gemini")
    tracker.start_episode()

    # Call 1: PlanningAgent
    r1 = tracker.record_call(
        agent_name="PlanningAgent",
        prompt_tokens=500,
        completion_tokens=200,
        duration=1.2
    )
    assert r1.total_tokens == 700
    assert r1.agent_name == "PlanningAgent"
    assert r1.cost_usd > 0.0

    # Call 2: CodingAgent
    tracker.record_call(
        agent_name="CodingAgent",
        prompt_tokens=1000,
        completion_tokens=400,
        duration=2.5
    )

    summary = tracker.get_episode_summary()
    assert summary["llm_calls_count"] == 2
    assert summary["prompt_tokens"] == 1500
    assert summary["completion_tokens"] == 600
    assert summary["total_tokens"] == 2100
    assert "PlanningAgent" in summary["agent_breakdown"]
    assert "CodingAgent" in summary["agent_breakdown"]
    assert summary["agent_breakdown"]["PlanningAgent"]["calls"] == 1
    assert summary["agent_breakdown"]["CodingAgent"]["calls"] == 1


def test_simulate_agent_call():
    tracker = CostTracker()
    tracker.start_episode()

    r = tracker.simulate_agent_call("RequirementAnalyzer")
    assert r.prompt_tokens > 0
    assert r.completion_tokens > 0
    assert r.is_llm_call is True

    # RetrievalAgent uses local search, 0 LLM tokens
    r_ret = tracker.simulate_agent_call("RetrievalAgent")
    assert r_ret.total_tokens == 0
    assert r_ret.is_llm_call is False


def test_cumulative_metrics():
    tracker = CostTracker(default_provider="openai_gpt4o")
    tracker.reset_all()

    # Episode 1
    tracker.start_episode()
    tracker.record_call("CodingAgent", 1000, 500)

    # Episode 2
    tracker.start_episode()
    tracker.record_call("CodingAgent", 2000, 500)

    cum = tracker.get_cumulative_summary()
    assert cum["total_episodes"] == 2
    assert cum["total_llm_calls"] == 2
    assert cum["total_tokens"] == 4000
    assert cum["mean_tokens_per_episode"] == 2000.0
    assert cum["total_cost_usd"] > 0.0
