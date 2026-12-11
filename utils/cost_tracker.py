"""
Cost and Token Tracking System for Cost-Aware Multi-Agent RL Orchestration.

Tracks token consumption, LLM invocation counts, and monetary cost (USD)
per agent, per episode, and across full benchmark evaluations.
"""

import time
import json
import threading
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
from contextlib import contextmanager

# Provider pricing per 1,000 tokens (USD)
# Source: Official provider pricing documentation
COST_PER_1K_TOKENS = {
    "groq": {"input": 0.0, "output": 0.0},                        # Free tier: 14,400 req/day
    "gemini": {"input": 0.000125, "output": 0.000375},           # Gemini 2.5 Flash ($0.125/$0.375 per 1M)
    "openai_gpt4o": {"input": 0.005, "output": 0.015},            # GPT-4o ($5.00/$15.00 per 1M)
    "openai_gpt4o_mini": {"input": 0.00015, "output": 0.0006},    # GPT-4o-mini ($0.15/$0.60 per 1M)
    "openrouter": {"input": 0.001, "output": 0.002},              # Blended average across models
    "deepseek_v3": {"input": 0.00014, "output": 0.00028},         # DeepSeek-V3
    "ollama": {"input": 0.0, "output": 0.0},                      # Local offline inference ($0.00)
}

# Empirical simulated token footprints per agent (prompt_tokens, completion_tokens, is_llm_call)
SIMULATED_AGENT_TOKEN_PROFILES = {
    "RequirementAnalyzer": {"prompt": 450, "completion": 180, "is_llm": True},
    "PlanningAgent": {"prompt": 620, "completion": 240, "is_llm": True},
    "RetrievalAgent": {"prompt": 0, "completion": 0, "is_llm": False},       # Local vector store query (0 LLM calls)
    "CodingAgent": {"prompt": 1250, "completion": 480, "is_llm": True},
    "TestingAgent": {"prompt": 0, "completion": 0, "is_llm": False},         # Local sandbox execution (0 LLM calls when tests present)
    "TestingAgent_Synthesizing": {"prompt": 850, "completion": 320, "is_llm": True},
    "ReviewAgent": {"prompt": 820, "completion": 210, "is_llm": True},
    "ErrorAnalysisAgent": {"prompt": 1150, "completion": 310, "is_llm": True},
    "SelfRepairAgent": {"prompt": 1420, "completion": 520, "is_llm": True},
    "Terminate": {"prompt": 0, "completion": 0, "is_llm": False},
}


@dataclass
class AgentCallRecord:
    """Record of an individual LLM agent invocation."""
    agent_name: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    provider: str
    model: Optional[str]
    cost_usd: float
    duration_sec: float
    timestamp: float = field(default_factory=time.time)
    is_llm_call: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CostTracker:
    """
    Centralized Token and Cost Tracking System.
    
    Tracks token usage per agent call, maintains running totals for the
    current episode, estimates USD cost based on provider rates, and aggregates
    cumulative benchmark metrics.
    """

    def __init__(self, default_provider: str = "groq"):
        self.default_provider = default_provider
        self._lock = threading.Lock()

        # Episode-level metrics
        self.episode_calls: List[AgentCallRecord] = []
        self.episode_prompt_tokens: int = 0
        self.episode_completion_tokens: int = 0
        self.episode_total_tokens: int = 0
        self.episode_llm_calls_count: int = 0

        # Cumulative metrics across episodes
        self.cumulative_calls: List[AgentCallRecord] = []
        self.cumulative_prompt_tokens: int = 0
        self.cumulative_completion_tokens: int = 0
        self.cumulative_total_tokens: int = 0
        self.cumulative_llm_calls_count: int = 0
        self.cumulative_episodes_count: int = 0

    @staticmethod
    def estimate_cost(
        prompt_tokens: int,
        completion_tokens: int,
        provider: str = "groq"
    ) -> float:
        """
        Calculates estimated cost in USD based on input/output token counts
        and provider rate table.
        """
        rates = COST_PER_1K_TOKENS.get(provider.lower(), COST_PER_1K_TOKENS["openrouter"])
        input_cost = (prompt_tokens / 1000.0) * rates["input"]
        output_cost = (completion_tokens / 1000.0) * rates["output"]
        return round(input_cost + output_cost, 6)

    def record_call(
        self,
        agent_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        duration: float = 0.0,
        is_llm_call: bool = True
    ) -> AgentCallRecord:
        """
        Records a single agent invocation, computes USD cost, and increments
        episode and cumulative tallies.
        """
        prov = (provider or self.default_provider).lower()
        tot_tokens = prompt_tokens + completion_tokens
        cost = self.estimate_cost(prompt_tokens, completion_tokens, prov)

        record = AgentCallRecord(
            agent_name=agent_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=tot_tokens,
            provider=prov,
            model=model,
            cost_usd=cost,
            duration_sec=round(duration, 4),
            is_llm_call=is_llm_call
        )

        with self._lock:
            self.episode_calls.append(record)
            self.episode_prompt_tokens += prompt_tokens
            self.episode_completion_tokens += completion_tokens
            self.episode_total_tokens += tot_tokens
            if is_llm_call and tot_tokens > 0:
                self.episode_llm_calls_count += 1

            self.cumulative_calls.append(record)
            self.cumulative_prompt_tokens += prompt_tokens
            self.cumulative_completion_tokens += completion_tokens
            self.cumulative_total_tokens += tot_tokens
            if is_llm_call and tot_tokens > 0:
                self.cumulative_llm_calls_count += 1

        return record

    def simulate_agent_call(
        self,
        agent_name: str,
        provider: Optional[str] = None,
        has_tests: bool = True
    ) -> AgentCallRecord:
        """
        Simulates an agent call with realistic token usage based on
        empirical distributions for fast benchmark evaluation.
        """
        profile_key = agent_name
        if agent_name == "TestingAgent" and not has_tests:
            profile_key = "TestingAgent_Synthesizing"

        profile = SIMULATED_AGENT_TOKEN_PROFILES.get(
            profile_key,
            {"prompt": 500, "completion": 200, "is_llm": True}
        )

        # Add slight realistic stochastic variance (+/- 10%)
        import numpy as np
        var = np.random.uniform(0.9, 1.1) if profile["is_llm"] else 1.0
        p_toks = int(profile["prompt"] * var)
        c_toks = int(profile["completion"] * var)

        return self.record_call(
            agent_name=agent_name,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            provider=provider or self.default_provider,
            model="simulated",
            duration=0.01,
            is_llm_call=profile["is_llm"]
        )

    def start_episode(self) -> None:
        """Resets episode-level tracking for a new problem run."""
        with self._lock:
            self.episode_calls = []
            self.episode_prompt_tokens = 0
            self.episode_completion_tokens = 0
            self.episode_total_tokens = 0
            self.episode_llm_calls_count = 0
            self.cumulative_episodes_count += 1

    def reset_episode(self) -> None:
        """Alias for start_episode."""
        self.start_episode()

    def reset_all(self) -> None:
        """Completely clears all episode and cumulative history."""
        with self._lock:
            self.episode_calls = []
            self.episode_prompt_tokens = 0
            self.episode_completion_tokens = 0
            self.episode_total_tokens = 0
            self.episode_llm_calls_count = 0

            self.cumulative_calls = []
            self.cumulative_prompt_tokens = 0
            self.cumulative_completion_tokens = 0
            self.cumulative_total_tokens = 0
            self.cumulative_llm_calls_count = 0
            self.cumulative_episodes_count = 0

    def get_episode_summary(self) -> Dict[str, Any]:
        """
        Returns summary dictionary of token counts, LLM API calls,
        and estimated USD costs across all supported providers for the current episode.
        """
        with self._lock:
            p_toks = self.episode_prompt_tokens
            c_toks = self.episode_completion_tokens
            t_toks = self.episode_total_tokens
            n_calls = self.episode_llm_calls_count
            records = list(self.episode_calls)

        # Cost breakdown across providers
        costs_by_provider = {
            prov: self.estimate_cost(p_toks, c_toks, prov)
            for prov in COST_PER_1K_TOKENS
        }

        # Breakdown per agent
        agent_stats = {}
        for r in records:
            if r.agent_name not in agent_stats:
                agent_stats[r.agent_name] = {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0
                }
            if r.is_llm_call and r.total_tokens > 0:
                agent_stats[r.agent_name]["calls"] += 1
            agent_stats[r.agent_name]["prompt_tokens"] += r.prompt_tokens
            agent_stats[r.agent_name]["completion_tokens"] += r.completion_tokens
            agent_stats[r.agent_name]["total_tokens"] += r.total_tokens
            agent_stats[r.agent_name]["cost_usd"] += r.cost_usd

        return {
            "llm_calls_count": n_calls,
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": t_toks,
            "cost_usd": costs_by_provider.get(self.default_provider, 0.0),
            "costs_by_provider": costs_by_provider,
            "agent_breakdown": agent_stats,
            "call_history": [r.to_dict() for r in records]
        }

    def get_cumulative_summary(self) -> Dict[str, Any]:
        """
        Returns cumulative metrics aggregated across all completed episodes.
        """
        with self._lock:
            p_toks = self.cumulative_prompt_tokens
            c_toks = self.cumulative_completion_tokens
            t_toks = self.cumulative_total_tokens
            n_calls = self.cumulative_llm_calls_count
            n_episodes = max(1, self.cumulative_episodes_count)

        costs_by_provider = {
            prov: self.estimate_cost(p_toks, c_toks, prov)
            for prov in COST_PER_1K_TOKENS
        }

        return {
            "total_episodes": n_episodes,
            "total_llm_calls": n_calls,
            "mean_llm_calls_per_episode": round(n_calls / n_episodes, 2),
            "total_prompt_tokens": p_toks,
            "total_completion_tokens": c_toks,
            "total_tokens": t_toks,
            "mean_tokens_per_episode": round(t_toks / n_episodes, 1),
            "total_cost_usd": costs_by_provider.get(self.default_provider, 0.0),
            "mean_cost_per_episode_usd": round(costs_by_provider.get(self.default_provider, 0.0) / n_episodes, 6),
            "costs_by_provider": costs_by_provider
        }

    @contextmanager
    def track_agent(
        self,
        agent_name: str,
        provider: Optional[str] = None,
        llm_client: Optional[Any] = None
    ):
        """
        Context manager for tracking real LLM client token consumption during an agent call.
        
        Example:
            with tracker.track_agent("CodingAgent", provider="gemini", llm_client=client):
                code = client.generate(...)
        """
        t0 = time.time()
        initial_p = getattr(llm_client, "total_prompt_tokens", 0) if llm_client else 0
        initial_c = getattr(llm_client, "total_completion_tokens", 0) if llm_client else 0
        try:
            yield
        finally:
            dur = time.time() - t0
            final_p = getattr(llm_client, "total_prompt_tokens", initial_p) if llm_client else initial_p
            final_c = getattr(llm_client, "total_completion_tokens", initial_c) if llm_client else initial_c
            delta_p = max(0, final_p - initial_p)
            delta_c = max(0, final_c - initial_c)
            self.record_call(
                agent_name=agent_name,
                prompt_tokens=delta_p,
                completion_tokens=delta_c,
                provider=provider or self.default_provider,
                duration=dur,
                is_llm_call=(delta_p + delta_c > 0)
            )


# Global default tracker instance
cost_tracker = CostTracker()
