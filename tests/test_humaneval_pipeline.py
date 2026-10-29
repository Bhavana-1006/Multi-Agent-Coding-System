import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pytest
import numpy as np

from evaluation.humaneval_pipeline import (
    pass_at_k,
    load_humaneval_problems,
    prepare_eval_code,
    evaluate_code_in_sandbox,
    run_baseline_trial,
    run_rl_trial,
    HumanEvalBenchmark,
    compute_pass_at_k_metrics,
)


def test_pass_at_k_analytical_values():
    """Verifies pass@k values against analytical Codex probabilities."""
    # When c = 0, pass@k is always 0.0
    assert pass_at_k(n=10, c=0, k=1) == 0.0
    assert pass_at_k(n=10, c=0, k=5) == 0.0
    assert pass_at_k(n=10, c=0, k=10) == 0.0

    # When c = n, pass@k is always 1.0
    assert pass_at_k(n=10, c=10, k=1) == 1.0
    assert pass_at_k(n=10, c=10, k=5) == 1.0
    assert pass_at_k(n=10, c=10, k=10) == 1.0

    # When k = 1, pass@1 is exactly c / n
    assert np.isclose(pass_at_k(n=10, c=1, k=1), 0.1)
    assert np.isclose(pass_at_k(n=10, c=4, k=1), 0.4)
    assert np.isclose(pass_at_k(n=10, c=8, k=1), 0.8)

    # When n - c < k, all subsets of size k must include at least 1 correct sample -> 1.0
    # e.g., n=10, c=9, k=5: only 1 incorrect sample exists, so any 5 samples contain at least 4 correct
    assert pass_at_k(n=10, c=9, k=5) == 1.0
    assert pass_at_k(n=10, c=6, k=5) == 1.0  # 10 - 6 = 4 < 5

    # Specific combinatorial probability:
    # n=10, c=1, k=5: 1 - comb(9, 5)/comb(10, 5) = 1 - 126/252 = 0.5
    assert np.isclose(pass_at_k(n=10, c=1, k=5), 0.5)


def test_pass_at_k_exceptions():
    """Verifies that invalid parameters raise ValueError."""
    with pytest.raises(ValueError, match="Cannot compute"):
        pass_at_k(n=5, c=2, k=10)

    with pytest.raises(ValueError, match="Number of correct samples"):
        pass_at_k(n=10, c=-1, k=1)

    with pytest.raises(ValueError, match="Number of correct samples"):
        pass_at_k(n=10, c=11, k=1)


def test_load_humaneval_dataset():
    """Verifies loading all 164 problems from HumanEval.jsonl.gz."""
    problems = load_humaneval_problems("data/HumanEval.jsonl.gz")
    assert len(problems) == 164

    first = problems[0]
    assert first["task_id"] == "HumanEval/0"
    assert first["entry_point"] == "has_close_elements"
    assert "def has_close_elements" in first["prompt"]
    assert "def check(candidate):" in first["test"]
    assert len(first["canonical_solution"].strip()) > 0
    assert first["difficulty"] in ("Easy", "Medium", "Hard")
    assert isinstance(first["category"], str)


def test_prepare_eval_code():
    """Verifies preparation of code for evaluation."""
    prompt = "def add(a: int, b: int) -> int:\n    \"\"\"Add two numbers\"\"\"\n"
    entry_point = "add"

    # Case 1: Completion body only
    body = "    return a + b"
    code1 = prepare_eval_code(body, prompt, entry_point)
    assert "def add(a: int, b: int)" in code1
    assert "return a + b" in code1

    # Case 2: Full re-implementation
    full = "def add(a: int, b: int) -> int:\n    return a + b"
    code2 = prepare_eval_code(full, prompt, entry_point)
    assert code2.count("def add") == 1

    # Case 3: Empty code
    assert prepare_eval_code("", prompt, entry_point) == ""


def test_evaluate_code_in_sandbox_canonical():
    """Verifies sandbox evaluation passes canonical solution for HumanEval/0."""
    problems = load_humaneval_problems("data/HumanEval.jsonl.gz", limit=1)
    p = problems[0]
    canonical_code = p["prompt"] + p["canonical_solution"]

    res = evaluate_code_in_sandbox(
        code=canonical_code,
        test_code=p["test"],
        entry_point=p["entry_point"],
        timeout=5.0
    )
    assert res["passed"] is True
    assert res["failed_tests"] == 0
    assert res["execution_time"] > 0.0


def test_evaluate_code_in_sandbox_buggy():
    """Verifies sandbox evaluation flags defective code with AssertionError."""
    problems = load_humaneval_problems("data/HumanEval.jsonl.gz", limit=1)
    p = problems[0]
    # Defective implementation that always returns True
    buggy_code = p["prompt"] + "\n    return True"

    res = evaluate_code_in_sandbox(
        code=buggy_code,
        test_code=p["test"],
        entry_point=p["entry_point"],
        timeout=5.0
    )
    assert res["passed"] is False
    assert res["error_type"] == "AssertionError"


def test_run_baseline_trial():
    """Verifies a single trial of the Baseline Pipeline."""
    problems = load_humaneval_problems("data/HumanEval.jsonl.gz", limit=1)
    p = problems[0]

    trial = run_baseline_trial(p, simulated=True, timeout=5.0)
    assert "passed" in trial
    assert isinstance(trial["passed"], bool)
    assert trial["steps"] == 6
    assert trial["action_history"] == [
        "RequirementAnalyzer", "PlanningAgent", "RetrievalAgent",
        "CodingAgent", "TestingAgent", "ReviewAgent"
    ]


def test_run_rl_trial():
    """Verifies a single trial of the RL Pipeline."""
    problems = load_humaneval_problems("data/HumanEval.jsonl.gz", limit=1)
    p = problems[0]

    trial = run_rl_trial(p, model=None, simulated=True, max_steps=8, timeout=5.0)
    assert "passed" in trial
    assert isinstance(trial["passed"], bool)
    assert trial["steps"] > 0
    assert "RequirementAnalyzer" in trial["action_history"]


def test_benchmark_mini_run_artifacts(tmp_path):
    """Runs a mini benchmark on 2 problems (n=2 samples) and verifies all artifacts."""
    problems = load_humaneval_problems("data/HumanEval.jsonl.gz", limit=2)
    output_dir = str(tmp_path / "benchmark_out")

    benchmark = HumanEvalBenchmark(
        n_samples=2,
        k_values=[1, 2],
        output_dir=output_dir,
        simulated=True,
        workers=2,
        timeout=5.0
    )

    results = benchmark.run_benchmark(problems, pipeline="all")

    # Verify return structure
    assert "baseline_summary" in results
    assert "rl_summary" in results
    assert "artifacts" in results

    # Verify generated artifact files on disk
    artifacts = results["artifacts"]
    assert os.path.exists(artifacts["summary_json"])
    assert os.path.exists(artifacts["full_json"])
    assert os.path.exists(artifacts["latex_table"])
    assert os.path.exists(artifacts["markdown_report"])
    assert os.path.exists(artifacts["csv_results"])

    # Verify LaTeX table contents
    with open(artifacts["latex_table"], "r", encoding="utf-8") as f:
        tex = f.read()
        assert "\\begin{table}" in tex
        assert "Baseline (Fixed Sequential)" in tex
        assert "RL Orchestrator" in tex
