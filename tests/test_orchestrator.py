import pytest
import numpy as np
from orchestrator.rl_orchestrator import MultiAgentCodingEnv
from execution.pytest_runner import run_tests_in_sandbox

def test_sandbox_execution_success():
    code = "def multiply(a, b): return a * b"
    test_code = "assert multiply(3, 4) == 12\nassert multiply(-2, 5) == -10"
    res = run_tests_in_sandbox(code, test_code)
    assert res.passed is True
    assert res.failed_tests == 0

def test_sandbox_execution_failure():
    code = "def multiply(a, b): return a + b"  # Buggy implementation
    test_code = "assert multiply(3, 4) == 12"
    res = run_tests_in_sandbox(code, test_code)
    assert res.passed is False
    assert res.error_type == "AssertionError"

def test_env_observation_space():
    env = MultiAgentCodingEnv(max_steps=5)
    obs, info = env.reset()
    assert obs.shape == (15,)
    assert env.observation_space.shape == (15,)
    assert isinstance(info, dict)
    assert env.action_space.n == 8

def test_cached_mode_initialization_and_reset():
    env = MultiAgentCodingEnv(cached=True)
    assert len(env._cached_trajectories) > 0
    assert env.cached_mean_reward > 0.0
    
    obs, info = env.reset()
    assert obs.shape == (15,)
    assert env._cached_step == 0
    assert len(env._cached_transitions) > 0
    assert "action_mask" in info
    assert len(info["action_mask"]) == 8

def test_cached_mode_action_matching():
    env = MultiAgentCodingEnv(cached=True)
    obs, info = env.reset()
    
    target_transition = env._cached_transitions[0]
    cached_action = target_transition["action"]
    expected_reward = target_transition["reward"]
    
    next_obs, reward, terminated, truncated, step_info = env.step(cached_action)
    assert next_obs.shape == (15,)
    assert reward == expected_reward
    assert env._cached_step == 1

def test_cached_mode_action_divergence_scaling():
    env = MultiAgentCodingEnv(cached=True)
    obs, info = env.reset()
    
    target_transition = env._cached_transitions[0]
    # Intentionally pick an action that doesn't match cached action
    divergent_action = (target_transition["action"] + 1) % 8
    
    next_obs, reward, terminated, truncated, step_info = env.step(divergent_action)
    assert next_obs.shape == (15,)
    assert step_info.get("scaled_by_cached_mean") is True
    assert step_info.get("cached_mean_reward") == env.cached_mean_reward
    assert env._cached_step == 1

def test_cached_mode_exhaustion_terminates():
    env = MultiAgentCodingEnv(cached=True)
    obs, info = env.reset()
    total_steps = len(env._cached_transitions)
    
    done = False
    step_count = 0
    while not done and step_count < total_steps + 2:
        curr_step = env._cached_step
        if curr_step < len(env._cached_transitions):
            act = env._cached_transitions[curr_step]["action"]
        else:
            act = 7
        obs, reward, term, trunc, info = env.step(act)
        done = term or trunc
        step_count += 1
        
    assert done is True
    assert env._cached_step >= total_steps


@pytest.mark.parametrize(
    "unsafe_code",
    [
        "import os\ndef f(): return os.getcwd()",
        "from subprocess import run\ndef f(): return 1",
        "import shutil\ndef f(): return 1",
        "import socket\ndef f(): return 1",
        "def f(): return __import__('os').getcwd()",
    ],
)
def test_sandbox_blocks_unsafe_imports(unsafe_code):
    from execution.pytest_runner import run_custom_input_in_sandbox

    res = run_tests_in_sandbox(unsafe_code, "assert f() == 1")
    assert res.passed is False
    assert res.error_type == "SecurityError"

    custom_res = run_custom_input_in_sandbox(unsafe_code, "f()")
    assert custom_res["success"] is False
    assert custom_res["error"] == "SecurityError"


def test_sandbox_allows_safe_imports_and_enforces_memory_limit():
    safe_code = "import math\nfrom typing import List\ndef area(r: float) -> float:\n    return round(math.pi * r * r, 2)"
    res = run_tests_in_sandbox(safe_code, "assert area(1.0) == 3.14")
    assert res.passed is True

    oom_code = "def eat():\n    data = bytearray(256 * 1024 * 1024)\n    return len(data)"
    oom_res = run_tests_in_sandbox(oom_code, "assert eat() > 0", memory_limit_mb=64)
    assert oom_res.passed is False
