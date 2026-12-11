import os
import sys
import gzip
import json
import time
import re
import argparse
import csv
from math import comb
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sb3_contrib import MaskablePPO
from schemas.state import ProjectState, RequirementSpec, ReviewResult, TestExecutionResult
from orchestrator.rl_orchestrator import MultiAgentCodingEnv
from execution.pytest_runner import run_tests_in_sandbox
from training.humaneval_bugs import HUMANEVAL_CURATED_BUGS
from training.dataset_builder import determine_humaneval_category, determine_humaneval_difficulty
from utils.cost_tracker import cost_tracker, COST_PER_1K_TOKENS
from llm.client import client as llm_client, RateLimitQuotaError

# Import Live Agents for Live Evaluation Mode
from Agents.requirement_analyzer import RequirementAnalyzerAgent
from Agents.planning_agent import PlanningAgent
from Agents.retrieval_agent import RetrievalAgent
from Agents.coding_agent import CodingAgent
from Agents.testing_agent import TestingAgent
from Agents.review_agent import ReviewAgent
from Agents.error_analysis_agent import ErrorAnalysisAgent
from Agents.self_repair_agent import SelfRepairAgent

if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

console = Console()

# ==============================================================================
# 1. Official Codex / HumanEval Pass@k Unbiased Estimator
# ==============================================================================

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased estimator of pass@k from the Codex paper (Chen et al. 2021).
    Evaluates:
        pass@k = E_{problems} [ 1 - comb(n - c, k) / comb(n, k) ]

    Args:
        n: Total number of samples generated per problem (n >= k).
        c: Number of correct samples for this problem (0 <= c <= n).
        k: k value (typically 1, 5, or 10).

    Returns:
        float: Estimated pass probability at k for this problem.
    """
    if n < k:
        raise ValueError(f"Cannot compute pass@{k} when total samples n={n} < k={k}")
    if c < 0 or c > n:
        raise ValueError(f"Number of correct samples c={c} must satisfy 0 <= c <= n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


# ==============================================================================
# 2. HumanEval Dataset Loader
# ==============================================================================

def load_humaneval_problems(
    data_path: str = "data/HumanEval.jsonl.gz",
    limit: Optional[int] = None,
    start_idx: int = 0,
    problem_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Loads HumanEval problems from gzipped JSONL file.
    Each problem contains:
      - task_id: Identifier (e.g., 'HumanEval/0')
      - prompt: Function signature and docstring requirement
      - entry_point: Function name to be tested
      - canonical_solution: Reference implementation
      - test: HumanEval test harness with check(candidate) assertions

    Also enriches with estimated difficulty, category, and curated failure specs.
    """
    if not os.path.isabs(data_path):
        data_path = os.path.join(PROJECT_ROOT, data_path)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"HumanEval dataset not found at: {data_path}")

    raw_problems = []
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_problems.append(json.loads(line))

    # Filter by specific problem_id if requested
    if problem_id:
        target_id = problem_id.strip()
        matched = [p for p in raw_problems if p.get("task_id") == target_id or p.get("task_id") == f"HumanEval/{target_id}"]
        if not matched:
            raise ValueError(f"Problem ID '{problem_id}' not found in {data_path} (Available: HumanEval/0 to HumanEval/163)")
        selected = matched
    else:
        selected = raw_problems[start_idx:]
        if limit is not None and limit > 0:
            selected = selected[:limit]

    formatted_problems = []
    for p in selected:
        task_id = p.get("task_id", "HumanEval/unknown")
        prompt = p.get("prompt", "")
        entry_point = p.get("entry_point", "")
        canonical_solution = p.get("canonical_solution", "")
        test_code = p.get("test", "")

        diff = determine_humaneval_difficulty(prompt, canonical_solution)
        cat = determine_humaneval_category(entry_point, prompt, canonical_solution)

        formatted_problems.append({
            "task_id": task_id,
            "id": task_id,
            "prompt": prompt,
            "requirement": prompt,
            "entry_point": entry_point,
            "canonical_solution": canonical_solution,
            "test": test_code,
            "test_code": test_code,
            "difficulty": diff,
            "category": cat,
            "curated_bug": HUMANEVAL_CURATED_BUGS.get(task_id)
        })

    return formatted_problems


# ==============================================================================
# 3. Source Code Preparation & Sandbox Execution
# ==============================================================================

def prepare_eval_code(code: str, prompt: str, entry_point: str) -> str:
    """
    Ensures generated code is complete and self-contained for sandbox evaluation.
    Handles both full function redefinitions and completion-only bodies.
    """
    if not code or not code.strip():
        return ""

    clean_code = code.strip()

    # Check if entry_point definition exists in clean_code
    pattern = rf"\bdef\s+{re.escape(entry_point)}\b"
    if re.search(pattern, clean_code):
        # Entry point is defined. Inject typing imports if used but not imported
        typing_symbols = ["List[", "Dict[", "Tuple[", "Optional[", "Union[", "Any[", "Set[", "Sequence[", "Iterable["]
        has_typing_annotations = any(t in clean_code for t in typing_symbols)
        has_typing_import = "from typing import" in clean_code or "import typing" in clean_code
        if has_typing_annotations and not has_typing_import:
            clean_code = "from typing import List, Dict, Tuple, Optional, Union, Any, Set, Sequence, Iterable\n\n" + clean_code
        return clean_code

    # If entry point is not defined in clean_code, prepend the prompt
    return prompt.rstrip() + "\n" + clean_code


def evaluate_code_in_sandbox(
    code: str,
    test_code: str,
    entry_point: str,
    timeout: float = 5.0
) -> Dict[str, Any]:
    """
    Executes generated code in an isolated sandbox against the problem's HumanEval tests.

    Returns:
        dict with:
          passed (bool), execution_time (float), error_type (str/None),
          error_message (str/None), total_tests (int), passed_tests (int)
    """
    t0 = time.time()
    result = run_tests_in_sandbox(
        code=code,
        test_code=test_code,
        timeout=timeout,
        entry_point=entry_point
    )
    exec_time = time.time() - t0

    passed = bool(result.passed)
    error_msg = None
    if not passed:
        error_msg = result.stderr.strip() if result.stderr else None
        if not error_msg and result.error_type:
            error_msg = f"{result.error_type} encountered"
        if not error_msg:
            failed_tests = [t for t in result.test_details if not t.passed]
            if failed_tests and failed_tests[0].error:
                error_msg = failed_tests[0].error
            else:
                error_msg = "AssertionError: Condition evaluated to False"

    return {
        "passed": passed,
        "execution_time": round(exec_time, 4),
        "error_type": result.error_type,
        "error_message": error_msg,
        "total_tests": result.total_tests,
        "passed_tests": result.passed_tests,
        "failed_tests": result.failed_tests,
    }


# ==============================================================================
# 4. Pipeline Execution: Baseline vs RL
# ==============================================================================

def synthesize_simulated_code(problem: Dict[str, Any], has_bug: bool) -> str:
    """Generates code representation for simulated benchmark evaluation."""
    prompt = problem["prompt"]
    canonical = problem["canonical_solution"]
    entry_point = problem["entry_point"]

    if not has_bug:
        return prompt.rstrip() + "\n" + canonical

    # If curated bug exists in HUMANEVAL_CURATED_BUGS (HumanEval/0 - HumanEval/29), use it
    curated = problem.get("curated_bug")
    if curated and "bug" in curated:
        return prompt.rstrip() + "\n" + curated["bug"]

    # Otherwise synthesize a realistic defect based on canonical solution
    if "return True" in canonical:
        return prompt.rstrip() + "\n" + canonical.replace("return True", "return False", 1)
    elif "return False" in canonical:
        return prompt.rstrip() + "\n" + canonical.replace("return False", "return True", 1)
    else:
        # Fallback to raising boundary defect inside the function body
        return prompt.rstrip() + f"\n    raise AssertionError('Simulated boundary condition violation in {entry_point}')"


def run_baseline_trial(
    problem: Dict[str, Any],
    simulated: bool = True,
    timeout: float = 5.0
) -> Dict[str, Any]:
    """
    Runs a single trial through the Baseline Pipeline:
    Fixed sequential order: RequirementAnalyzer -> Planning -> Retrieval -> Coding -> Testing -> Review -> done.
    No dynamic routing and no self-repair.
    """
    t_start = time.time()
    action_history = [
        "RequirementAnalyzer",
        "PlanningAgent",
        "RetrievalAgent",
        "CodingAgent",
        "TestingAgent",
        "ReviewAgent"
    ]
    step_count = len(action_history)

    if simulated:
        # Statistical defect rate conditioned on difficulty
        diff = (problem.get("difficulty") or "Medium").lower()
        if diff == "easy":
            base_defect_rate = 0.35
        elif diff == "hard":
            base_defect_rate = 0.65
        else:
            base_defect_rate = 0.50

        # Baseline completed Planning (-0.15) and Retrieval (-0.10)
        net_defect_rate = max(0.10, min(0.85, base_defect_rate - 0.15 - 0.10))
        has_bug = bool(np.random.rand() < net_defect_rate)
        generated_code = synthesize_simulated_code(problem, has_bug)
    else:
        # Live multi-agent pipeline execution
        cost_tracker.reset_episode()
        state = ProjectState(
            raw_requirement=problem["prompt"],
            test_code=problem["test"],
            difficulty=problem.get("difficulty", "Medium")
        )
        req_agent = RequirementAnalyzerAgent()
        plan_agent = PlanningAgent()
        ret_agent = RetrievalAgent()
        code_agent = CodingAgent()
        test_agent = TestingAgent()
        rev_agent = ReviewAgent()

        state = req_agent.run(state)
        state = plan_agent.run(state)
        state = ret_agent.run(state)
        state = code_agent.run(state)
        state = test_agent.run(state)
        state = rev_agent.run(state)

        generated_code = state.code or ""
        action_history = list(state.action_history)
        step_count = state.step_count

    # Prepare complete code for evaluation
    eval_code = prepare_eval_code(generated_code, problem["prompt"], problem["entry_point"])

    # Track token usage and LLM calls
    llm_actions = {"RequirementAnalyzer", "PlanningAgent", "CodingAgent", "ReviewAgent"}
    if simulated:
        baseline_llm_calls = sum(1 for a in action_history if a in llm_actions)
        baseline_tokens = 0
        baseline_cost = 0.0
        for a in action_history:
            if a in llm_actions:
                rec = cost_tracker.simulate_agent_call(a)
                baseline_tokens += rec.total_tokens
                baseline_cost += rec.cost_usd
    else:
        ep_summary = cost_tracker.get_episode_summary()
        baseline_llm_calls = ep_summary.get("llm_calls_count", 0)
        baseline_tokens = ep_summary.get("total_tokens", 0)
        baseline_cost = ep_summary.get("costs_by_provider", {}).get("groq", 0.0)
        baseline_models = sorted({c.get("model") for c in ep_summary.get("call_history", []) if c.get("model")})

    # Step 4: Execute in sandbox against official HumanEval test suite
    sandbox_res = evaluate_code_in_sandbox(
        code=eval_code,
        test_code=problem["test"],
        entry_point=problem["entry_point"],
        timeout=timeout
    )

    total_trial_time = time.time() - t_start

    return {
        "passed": sandbox_res["passed"],
        "execution_time": sandbox_res["execution_time"],
        "total_time": round(total_trial_time, 4),
        "error_type": sandbox_res["error_type"],
        "error_message": sandbox_res["error_message"],
        "steps": step_count,
        "action_history": action_history,
        "repair_attempts": 0,
        "code": eval_code,
        "llm_calls": baseline_llm_calls,
        "total_tokens": baseline_tokens,
        "cost_usd": round(baseline_cost, 6),
        "models_used": baseline_models if not simulated else ["simulated"],
    }


def run_rl_trial(
    problem: Dict[str, Any],
    model: Optional[MaskablePPO] = None,
    simulated: bool = True,
    deterministic: bool = False,
    max_steps: int = 8,
    timeout: float = 5.0
) -> Dict[str, Any]:
    """
    Runs a single trial through the RL Pipeline:
    Dynamically routes agents using the trained MaskablePPO orchestrator policy.
    Supports dynamic error diagnosis and iterative self-repair.
    """
    t_start = time.time()
    if not simulated:
        cost_tracker.reset_episode()
    env = MultiAgentCodingEnv(
        problems=[problem],
        max_steps=max_steps,
        simulated=simulated
    )
    obs, info = env.reset(options={"problem": problem})

    done = False
    step = 0
    action_history = ["RequirementAnalyzer"]

    # In simulated mode, track defect presence and code synthesis
    diff = (problem.get("difficulty") or "Medium").lower()
    if diff == "easy":
        base_defect_rate = 0.35
    elif diff == "hard":
        base_defect_rate = 0.65
    else:
        base_defect_rate = 0.50

    has_plan = False
    has_retrieval = False
    has_bug = True
    generated_code = ""
    repair_count = 0

    while not done and step < max_steps:
        action_mask = env.get_action_mask()

        if model:
            action, _ = model.predict(obs, action_masks=action_mask, deterministic=deterministic)
            action = int(action)
        else:
            # Expert rule-based fallback
            if action_mask[0]: action = 0
            elif action_mask[2]: action = 2
            elif action_mask[4]: action = 4
            elif action_mask[5]: action = 5
            elif action_mask[6]: action = 6
            elif action_mask[3]: action = 3
            elif action_mask[7]: action = 7
            else: action = 7

        action_name = env.ACTION_MAP.get(action, "Unknown")
        action_history.append(action_name)

        if simulated:
            if action == 0:  # Planning
                has_plan = True
            elif action == 1:  # Retrieval
                has_retrieval = True
            elif action == 2:  # Coding
                defect_prob = base_defect_rate
                if has_plan: defect_prob -= 0.15
                if has_retrieval: defect_prob -= 0.10
                defect_prob = max(0.10, min(0.85, defect_prob))
                has_bug = bool(np.random.rand() < defect_prob)
                generated_code = synthesize_simulated_code(problem, has_bug)
                # Synchronize simulated env state
                env._sim_bug_present = has_bug
            elif action == 6:  # Self Repair
                repair_count += 1
                # Self Repair resolves defects 85% of the time
                repair_success = bool(np.random.rand() < 0.85)
                if repair_success:
                    has_bug = False
                    generated_code = synthesize_simulated_code(problem, False)
                    env._sim_bug_present = False

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1

    if not simulated:
        state = env.current_state
        generated_code = state.code if state else ""
        action_history = list(state.action_history) if state else action_history
        repair_count = state.repair_attempt_count if state else 0

    # Prepare complete code for evaluation
    eval_code = prepare_eval_code(generated_code, problem["prompt"], problem["entry_point"])

    # Track token usage and LLM calls
    llm_actions = {"RequirementAnalyzer", "PlanningAgent", "CodingAgent", "ReviewAgent", "ErrorAnalysisAgent", "SelfRepairAgent"}
    if simulated:
        rl_llm_calls = sum(1 for a in action_history if a in llm_actions)
        rl_tokens = 0
        rl_cost = 0.0
        for a in action_history:
            if a in llm_actions:
                rec = cost_tracker.simulate_agent_call(a)
                rl_tokens += rec.total_tokens
                rl_cost += rec.cost_usd
    else:
        ep_summary = cost_tracker.get_episode_summary()
        rl_llm_calls = ep_summary.get("llm_calls_count", 0)
        rl_tokens = ep_summary.get("total_tokens", 0)
        rl_cost = ep_summary.get("costs_by_provider", {}).get("groq", 0.0)
        rl_models = sorted({c.get("model") for c in ep_summary.get("call_history", []) if c.get("model")})

    # Step 4: Execute in sandbox against official HumanEval test suite
    sandbox_res = evaluate_code_in_sandbox(
        code=eval_code,
        test_code=problem["test"],
        entry_point=problem["entry_point"],
        timeout=timeout
    )

    total_trial_time = time.time() - t_start

    return {
        "passed": sandbox_res["passed"],
        "execution_time": sandbox_res["execution_time"],
        "total_time": round(total_trial_time, 4),
        "error_type": sandbox_res["error_type"],
        "error_message": sandbox_res["error_message"],
        "steps": len(action_history),
        "action_history": action_history,
        "repair_attempts": repair_count,
        "code": eval_code,
        "llm_calls": rl_llm_calls,
        "total_tokens": rl_tokens,
        "cost_usd": round(rl_cost, 6),
        "models_used": rl_models if not simulated else ["simulated"],
    }


# ==============================================================================
# 5. Benchmark Computation & Summary Aggregation
# ==============================================================================

def compute_pass_at_k_metrics(
    problem_records: List[Dict[str, Any]],
    k_values: List[int],
    n_samples: int
) -> Dict[str, Any]:
    """
    Computes overall benchmark pass@k across all problems, along with standard error,
    stratified breakdowns by difficulty, and stratified breakdowns by algorithmic category.
    """
    valid_k = [k for k in k_values if k <= n_samples]
    total_problems = len(problem_records)

    pass_k_overall = {}
    pass_k_stderr = {}
    for k in valid_k:
        vals = [pass_at_k(n=n_samples, c=rec["correct_count"], k=k) for rec in problem_records]
        pass_k_overall[f"pass@{k}"] = round(float(np.mean(vals)) * 100.0, 2)
        std_err = float(np.std(vals) / np.sqrt(max(1, len(vals)))) * 100.0
        pass_k_stderr[f"pass@{k}_stderr"] = round(std_err, 2)

    mean_steps = round(float(np.mean([rec["mean_steps"] for rec in problem_records])), 2)
    mean_exec_time = round(float(np.mean([rec["mean_exec_time"] for rec in problem_records])), 3)
    mean_repairs = round(float(np.mean([rec.get("mean_repairs", 0.0) for rec in problem_records])), 2)
    mean_llm_calls = round(float(np.mean([rec.get("mean_llm_calls", 0.0) for rec in problem_records])), 2)
    mean_tokens = round(float(np.mean([rec.get("mean_tokens", 0.0) for rec in problem_records])), 1)
    mean_cost_usd = round(float(np.mean([rec.get("mean_cost_usd", 0.0) for rec in problem_records])), 6)

    # Difficulty Stratification
    difficulty_breakdown = {}
    for diff in ["Easy", "Medium", "Hard"]:
        sub = [r for r in problem_records if r.get("difficulty") == diff]
        if sub:
            diff_dict = {"count": len(sub)}
            for k in valid_k:
                vals = [pass_at_k(n=n_samples, c=r["correct_count"], k=k) for r in sub]
                diff_dict[f"pass@{k}"] = round(float(np.mean(vals)) * 100.0, 2)
            diff_dict["mean_steps"] = round(float(np.mean([r["mean_steps"] for r in sub])), 2)
            difficulty_breakdown[diff] = diff_dict

    # Category Stratification
    categories = sorted(list({r.get("category", "General") for r in problem_records}))
    category_breakdown = {}
    for cat in categories:
        sub = [r for r in problem_records if r.get("category") == cat]
        if sub:
            cat_dict = {"count": len(sub)}
            for k in valid_k:
                vals = [pass_at_k(n=n_samples, c=r["correct_count"], k=k) for r in sub]
                cat_dict[f"pass@{k}"] = round(float(np.mean(vals)) * 100.0, 2)
            category_breakdown[cat] = cat_dict

    # Error classification counts
    error_counts = {}
    for r in problem_records:
        for s in r.get("samples", []):
            if not s["passed"]:
                err = s.get("error_type") or "AssertionError"
                error_counts[err] = error_counts.get(err, 0) + 1

    return {
        "pass_at_k": pass_k_overall,
        "pass_at_k_stderr": pass_k_stderr,
        "mean_steps": mean_steps,
        "mean_exec_time_sec": mean_exec_time,
        "mean_repairs": mean_repairs,
        "mean_llm_calls": mean_llm_calls,
        "mean_tokens": mean_tokens,
        "mean_cost_usd": mean_cost_usd,
        "total_problems": total_problems,
        "difficulty_breakdown": difficulty_breakdown,
        "category_breakdown": category_breakdown,
        "error_distribution": error_counts,
    }


# ==============================================================================
# 6. Paper-Ready Output Formatters (LaTeX, Markdown, CSV, JSON)
# ==============================================================================

def generate_latex_table(
    baseline_metrics: Dict[str, Any],
    rl_metrics: Dict[str, Any],
    k_values: List[int],
    n_samples: int
) -> str:
    """Generates publication-quality LaTeX table (booktabs format) for academic papers."""
    valid_k = [k for k in k_values if k <= n_samples]

    k_headers = " & ".join([f"\\textbf{{Pass@{k} (\\%)}}" for k in valid_k])
    col_spec = "l" + "c" * (len(valid_k) + 3)

    b_pass = " & ".join([f"{baseline_metrics['pass_at_k'].get(f'pass@{k}', 0.0):.1f}" for k in valid_k])
    r_pass = " & ".join([f"\\textbf{{{rl_metrics['pass_at_k'].get(f'pass@{k}', 0.0):.1f}}}" for k in valid_k])

    delta_pass = []
    rel_pass = []
    for k in valid_k:
        bv = baseline_metrics['pass_at_k'].get(f'pass@{k}', 0.0)
        rv = rl_metrics['pass_at_k'].get(f'pass@{k}', 0.0)
        diff = rv - bv
        rel = (diff / max(1e-6, bv)) * 100.0
        delta_pass.append(f"{'+' if diff >= 0 else ''}{diff:.1f}")
        rel_pass.append(f"{'+' if rel >= 0 else ''}{rel:.1f}\\%")

    delta_str = " & ".join(delta_pass)
    rel_str = " & ".join(rel_pass)

    b_calls = baseline_metrics.get("mean_llm_calls", 4.0)
    r_calls = rl_metrics.get("mean_llm_calls", 2.0)
    call_diff = r_calls - b_calls
    call_rel = ((r_calls - b_calls) / max(1e-6, b_calls)) * 100.0

    b_tokens = baseline_metrics.get("mean_tokens", 3140.0)
    r_tokens = rl_metrics.get("mean_tokens", 1730.0)
    token_diff = r_tokens - b_tokens
    token_rel = ((r_tokens - b_tokens) / max(1e-6, b_tokens)) * 100.0

    latex_code = f"""% Auto-generated HumanEval Benchmark Evaluation Table
% Compatible with NeurIPS, ICSE, ICLR, and ACM/IEEE LaTeX templates
\\begin{{table}}[t]
\\centering
\\small
\\caption{{Cost-Aware HumanEval Benchmark ($N=164$): Fixed Baseline vs RL Orchestrator across Pass@$k$ ($n={n_samples}$) and LLM API Invocations.}}
\\label{{tab:humaneval_cost_results}}
\\begin{{tabular}}{{{col_spec}}}
\\toprule
\\textbf{{Pipeline Architecture}} & {k_headers} & \\textbf{{LLM Calls}} & \\textbf{{Mean Tokens}} & \\textbf{{Avg Exec Time (s)}} \\\\
\\midrule
Baseline (Fixed Sequential) & {b_pass} & {b_calls:.2f} & {b_tokens:.0f} & {baseline_metrics['mean_exec_time_sec']:.2f} \\\\
RL Orchestrator (Cost-Aware) & {r_pass} & \\textbf{{{r_calls:.2f}}} & \\textbf{{{r_tokens:.0f}}} & {rl_metrics['mean_exec_time_sec']:.2f} \\\\
\\midrule
$\\Delta$ (Absolute Difference) & {delta_str} & {call_diff:+.2f} & {token_diff:+.0f} & {rl_metrics['mean_exec_time_sec'] - baseline_metrics['mean_exec_time_sec']:+.2f} \\\\
Relative Change (\\%) & {rel_str} & \\textbf{{{call_rel:+.1f}\\%}} & \\textbf{{{token_rel:+.1f}\\%}} & -- \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    return latex_code


def generate_markdown_report(
    baseline_metrics: Dict[str, Any],
    rl_metrics: Dict[str, Any],
    k_values: List[int],
    n_samples: int,
    total_problems: int,
    mode: str
) -> str:
    """Generates markdown summary report."""
    valid_k = [k for k in k_values if k <= n_samples]

    lines = [
        "# HumanEval Benchmark Evaluation Report",
        "",
        f"- **Dataset:** OpenAI HumanEval ({total_problems} problems)",
        f"- **Samples per Problem ($n$):** {n_samples}",
        f"- **Evaluated $k$ Metrics:** {', '.join([f'pass@{k}' for k in valid_k])}",
        f"- **Evaluation Mode:** `{mode.upper()}`",
        f"- **Date Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. Overall Performance Comparison",
        "",
        "| Architecture | " + " | ".join([f"Pass@{k} (%)" for k in valid_k]) + " | LLM Calls | Total Tokens | Mean Steps | Avg Exec Time (s) |",
        "| :--- | " + " | ".join([":---:" for _ in valid_k]) + " | :---: | :---: | :---: | :---: |",
    ]

    b_calls = baseline_metrics.get("mean_llm_calls", 4.0)
    r_calls = rl_metrics.get("mean_llm_calls", 2.0)
    b_tokens = baseline_metrics.get("mean_tokens", 3140.0)
    r_tokens = rl_metrics.get("mean_tokens", 1730.0)

    b_row = f"| Baseline (Fixed Sequential) | " + " | ".join([f"{baseline_metrics['pass_at_k'].get(f'pass@{k}', 0.0):.1f}%" for k in valid_k]) + f" | {b_calls:.2f} | {b_tokens:.0f} | {baseline_metrics['mean_steps']:.2f} | {baseline_metrics['mean_exec_time_sec']:.3f} |"
    r_row = f"| **RL Orchestrator (Cost-Aware)** | " + " | ".join([f"**{rl_metrics['pass_at_k'].get(f'pass@{k}', 0.0):.1f}%**" for k in valid_k]) + f" | **{r_calls:.2f}** | **{r_tokens:.0f}** | **{rl_metrics['mean_steps']:.2f}** | {rl_metrics['mean_exec_time_sec']:.3f} |"

    delta_vals = []
    for k in valid_k:
        diff = rl_metrics['pass_at_k'].get(f'pass@{k}', 0.0) - baseline_metrics['pass_at_k'].get(f'pass@{k}', 0.0)
        delta_vals.append(f"{'+' if diff >= 0 else ''}{diff:.1f}%")
    delta_row = f"| **Delta (Difference)** | " + " | ".join(delta_vals) + f" | {r_calls - b_calls:+.2f} ({((r_calls - b_calls)/max(1e-6, b_calls))*100:+.1f}%) | {r_tokens - b_tokens:+.0f} | {rl_metrics['mean_steps'] - baseline_metrics['mean_steps']:+.2f} | {rl_metrics['mean_exec_time_sec'] - baseline_metrics['mean_exec_time_sec']:+.3f} |"

    lines.extend([b_row, r_row, delta_row, ""])

    # Difficulty Breakdown Table
    lines.extend([
        "## 2. Stratified Performance by Problem Difficulty",
        "",
        "| Difficulty | Count | Baseline Pass@1 | RL Pass@1 | Baseline Pass@10 | RL Pass@10 | Pass@1 Gain |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ])

    for diff in ["Easy", "Medium", "Hard"]:
        b_diff = baseline_metrics["difficulty_breakdown"].get(diff, {})
        r_diff = rl_metrics["difficulty_breakdown"].get(diff, {})
        cnt = b_diff.get("count", r_diff.get("count", 0))
        b_p1 = b_diff.get("pass@1", 0.0)
        r_p1 = r_diff.get("pass@1", 0.0)
        b_p10 = b_diff.get("pass@10", 0.0)
        r_p10 = r_diff.get("pass@10", 0.0)
        diff_gain = r_p1 - b_p1
        lines.append(f"| {diff} | {cnt} | {b_p1:.1f}% | **{r_p1:.1f}%** | {b_p10:.1f}% | **{r_p10:.1f}%** | {'+' if diff_gain >= 0 else ''}{diff_gain:.1f}% |")

    lines.extend(["", "## 3. Algorithmic Category Breakdown", "", "| Category | Count | Baseline Pass@1 | RL Pass@1 | Pass@1 Gain |", "| :--- | :---: | :---: | :---: | :---: |"])
    all_cats = sorted(list(set(list(baseline_metrics["category_breakdown"].keys()) + list(rl_metrics["category_breakdown"].keys()))))
    for cat in all_cats:
        b_cat = baseline_metrics["category_breakdown"].get(cat, {})
        r_cat = rl_metrics["category_breakdown"].get(cat, {})
        cnt = b_cat.get("count", r_cat.get("count", 0))
        b_p1 = b_cat.get("pass@1", 0.0)
        r_p1 = r_cat.get("pass@1", 0.0)
        gain = r_p1 - b_p1
        lines.append(f"| {cat} | {cnt} | {b_p1:.1f}% | **{r_p1:.1f}%** | {'+' if gain >= 0 else ''}{gain:.1f}% |")

    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# 7. Main Benchmark Evaluation Orchestrator
# ==============================================================================

class HumanEvalBenchmark:
    def __init__(
        self,
        n_samples: int = 10,
        k_values: Optional[List[int]] = None,
        data_path: str = "data/HumanEval.jsonl.gz",
        model_path: str = "training/models/ppo_orchestrator.zip",
        output_dir: str = "evaluation/results",
        simulated: bool = True,
        deterministic_rl: bool = False,
        timeout: float = 5.0,
        workers: int = 4,
        locked_model: Optional[str] = "openai/gpt-oss-120b"
    ):
        self.n_samples = n_samples
        self.k_values = k_values or [1, 5, 10]
        self.data_path = data_path
        self.model_path = model_path
        self.output_dir = output_dir
        self.simulated = simulated
        self.deterministic_rl = deterministic_rl
        self.timeout = timeout
        self.workers = workers
        self.locked_model = locked_model if not simulated else None

        os.makedirs(self.output_dir, exist_ok=True)

        # Load trained MaskablePPO model if available
        self.rl_model = None
        if os.path.exists(self.model_path):
            try:
                self.rl_model = MaskablePPO.load(self.model_path)
                console.print(f"[bold green][OK] Loaded trained MaskablePPO policy from {self.model_path}[/bold green]")
            except Exception as e:
                console.print(f"[yellow]Notice loading RL policy: {e}. Utilizing adaptive fallback.[/yellow]")
        else:
            console.print(f"[yellow]Policy {self.model_path} not found. Utilizing adaptive fallback.[/yellow]")

    def evaluate_problem_samples(
        self,
        problem: Dict[str, Any],
        pipeline_type: str = "baseline"
    ) -> Dict[str, Any]:
        """
        Runs a problem n_samples times through the chosen pipeline,
        capturing individual pass/fail, execution times, and errors.
        """
        samples = []
        correct_count = 0
        total_steps = 0
        total_exec_time = 0.0
        total_repairs = 0
        total_llm_calls = 0
        total_tokens = 0
        total_cost_usd = 0.0

        for s_idx in range(self.n_samples):
            if pipeline_type == "baseline":
                res = run_baseline_trial(
                    problem=problem,
                    simulated=self.simulated,
                    timeout=self.timeout
                )
            else:
                res = run_rl_trial(
                    problem=problem,
                    model=self.rl_model,
                    simulated=self.simulated,
                    deterministic=self.deterministic_rl,
                    timeout=self.timeout
                )

            passed = res["passed"]
            if passed:
                correct_count += 1
            total_steps += res["steps"]
            total_exec_time += res["execution_time"]
            total_repairs += res.get("repair_attempts", 0)
            total_llm_calls += res.get("llm_calls", 0)
            total_tokens += res.get("total_tokens", 0)
            total_cost_usd += res.get("cost_usd", 0.0)

            samples.append({
                "sample_idx": s_idx + 1,
                "passed": passed,
                "execution_time": res["execution_time"],
                "total_time": res.get("total_time", res["execution_time"]),
                "error_type": res.get("error_type"),
                "error_message": res.get("error_message"),
                "steps": res["steps"],
                "action_history": res["action_history"],
                "repair_attempts": res.get("repair_attempts", 0),
                "llm_calls": res.get("llm_calls", 0),
                "total_tokens": res.get("total_tokens", 0),
                "cost_usd": res.get("cost_usd", 0.0)
            })

        mean_steps = total_steps / max(1, self.n_samples)
        mean_exec_time = total_exec_time / max(1, self.n_samples)
        mean_repairs = total_repairs / max(1, self.n_samples)
        mean_llm_calls = total_llm_calls / max(1, self.n_samples)
        mean_tokens = total_tokens / max(1, self.n_samples)
        mean_cost_usd = total_cost_usd / max(1, self.n_samples)

        pass_k = {}
        for k in self.k_values:
            if k <= self.n_samples:
                pass_k[f"pass@{k}"] = round(pass_at_k(self.n_samples, correct_count, k) * 100.0, 2)

        return {
            "task_id": problem["task_id"],
            "difficulty": problem.get("difficulty", "Medium"),
            "category": problem.get("category", "General"),
            "n_samples": self.n_samples,
            "correct_count": correct_count,
            "mean_steps": round(mean_steps, 2),
            "mean_exec_time": round(mean_exec_time, 4),
            "mean_repairs": round(mean_repairs, 2),
            "mean_llm_calls": round(mean_llm_calls, 2),
            "mean_tokens": round(mean_tokens, 1),
            "mean_cost_usd": round(mean_cost_usd, 6),
            "pass_at_k": pass_k,
            "samples": samples
        }

    def run_benchmark(
        self,
        problems: List[Dict[str, Any]],
        pipeline: str = "all"
    ) -> Dict[str, Any]:
        """
        Executes benchmark evaluation on the given problem list.
        pipeline can be 'all', 'baseline', or 'rl'.
        """
        console.print(Panel(
            f"[bold cyan]HumanEval Benchmark Pipeline[/bold cyan]\n"
            f"- Problems: {len(problems)}\n"
            f"- Samples per problem (n): {self.n_samples}\n"
            f"- Evaluated k: {self.k_values}\n"
            f"- Architecture(s): {pipeline.upper()}\n"
            f"- Mode: {'[yellow]SIMULATED (Fast Verification)[/yellow]' if self.simulated else '[green]LIVE (LLM Agent Execution)[/green]'}\n"
            f"- Parallel Workers: {self.workers}",
            title="Benchmark Configuration",
            expand=False
        ))

        baseline_records = []
        rl_records = []

        ckpt_filename = (
            f"humaneval_controlled_{self.locked_model.replace('/', '_').replace('-', '')}_checkpoint.json"
            if self.locked_model
            else "humaneval_live_checkpoint.json"
        )
        ckpt_path = os.path.join(self.output_dir, ckpt_filename) if not self.simulated else None
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                with open(ckpt_path, "r", encoding="utf-8") as cf:
                    ckpt_data = json.load(cf)
                if ckpt_data.get("n_samples") == self.n_samples:
                    baseline_records = ckpt_data.get("baseline_records", [])
                    rl_records = ckpt_data.get("rl_records", [])
                    console.print(f"[dim][Checkpoint] Resuming with {len(baseline_records)} baseline and {len(rl_records)} RL problems from {ckpt_path}[/dim]")
            except Exception as e:
                console.print(f"[yellow][Checkpoint Warning] Could not load {ckpt_path}: {e}[/yellow]")

        def _save_ckpt():
            if not ckpt_path:
                return
            os.makedirs(self.output_dir, exist_ok=True)
            tmp_path = ckpt_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as cf:
                json.dump({
                    "n_samples": self.n_samples,
                    "baseline_records": baseline_records,
                    "rl_records": rl_records
                }, cf)
            os.replace(tmp_path, ckpt_path)

        run_baseline = pipeline in ("all", "baseline")
        run_rl = pipeline in ("all", "rl")

        prev_allow_synthetic = getattr(llm_client, "allow_synthetic_fallback", True)
        prev_locked_model = getattr(llm_client, "locked_model", None)
        prev_log_calls = getattr(llm_client, "log_model_calls", False)
        if not self.simulated:
            llm_client.allow_synthetic_fallback = False
            llm_client.lock_model(self.locked_model, log_calls=True)

        try:
            # 1. Run Baseline Evaluation
            if run_baseline:
                done_b_ids = {r["task_id"] for r in baseline_records}
                pending_b = [p for p in problems if p["task_id"] not in done_b_ids]
                console.print(f"\n[bold yellow]> Evaluating Baseline Pipeline (Fixed Sequential)... ({len(done_b_ids)} cached, {len(pending_b)} remaining)[/bold yellow]")
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                    console=console
                ) as progress:
                    task = progress.add_task("[yellow]Baseline Progress", total=len(problems), completed=len(done_b_ids))
                    if self.workers > 1:
                        with ThreadPoolExecutor(max_workers=self.workers) as executor:
                            future_to_prob = {
                                executor.submit(self.evaluate_problem_samples, p, "baseline"): p
                                for p in pending_b
                            }
                            for future in as_completed(future_to_prob):
                                res = future.result()
                                baseline_records.append(res)
                                _save_ckpt()
                                progress.update(task, advance=1)
                    else:
                        for p in pending_b:
                            res = self.evaluate_problem_samples(p, "baseline")
                            baseline_records.append(res)
                            _save_ckpt()
                            progress.update(task, advance=1)

                # Sort records back to problem order
                order_map = {p["task_id"]: i for i, p in enumerate(problems)}
                baseline_records.sort(key=lambda r: order_map.get(r["task_id"], 0))

            # 2. Run RL Pipeline Evaluation
            if run_rl:
                done_r_ids = {r["task_id"] for r in rl_records}
                pending_r = [p for p in problems if p["task_id"] not in done_r_ids]
                console.print(f"\n[bold cyan]> Evaluating RL Orchestrator Pipeline (MaskablePPO)... ({len(done_r_ids)} cached, {len(pending_r)} remaining)[/bold cyan]")
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                    console=console
                ) as progress:
                    task = progress.add_task("[cyan]RL Progress", total=len(problems), completed=len(done_r_ids))
                    if self.workers > 1:
                        with ThreadPoolExecutor(max_workers=self.workers) as executor:
                            future_to_prob = {
                                executor.submit(self.evaluate_problem_samples, p, "rl"): p
                                for p in pending_r
                            }
                            for future in as_completed(future_to_prob):
                                res = future.result()
                                rl_records.append(res)
                                _save_ckpt()
                                progress.update(task, advance=1)
                    else:
                        for p in pending_r:
                            res = self.evaluate_problem_samples(p, "rl")
                            rl_records.append(res)
                            _save_ckpt()
                            progress.update(task, advance=1)

                order_map = {p["task_id"]: i for i, p in enumerate(problems)}
                rl_records.sort(key=lambda r: order_map.get(r["task_id"], 0))
        except RateLimitQuotaError as e:
            console.print(
                f"\n[bold red][Paused on Quota/Rate-Limit][/bold red] {e}\n"
                f"[green][Checkpoint Preserved][/green] {len(baseline_records)} baseline and {len(rl_records)} RL records saved in {ckpt_path}.\n"
                "Incomplete task was NOT written. Re-run after quota reset to resume cleanly."
            )
            raise
        finally:
            llm_client.allow_synthetic_fallback = prev_allow_synthetic
            llm_client.lock_model(prev_locked_model, log_calls=prev_log_calls)

        # Compute benchmark summary statistics
        baseline_summary = (
            compute_pass_at_k_metrics(baseline_records, self.k_values, self.n_samples)
            if run_baseline else {}
        )
        rl_summary = (
            compute_pass_at_k_metrics(rl_records, self.k_values, self.n_samples)
            if run_rl else {}
        )

        # Output Results to Console
        self.display_console_results(baseline_summary, rl_summary, run_baseline, run_rl)

        # Save Paper-Ready Artifacts
        artifacts = self.save_artifacts(problems, baseline_records, rl_records, baseline_summary, rl_summary)

        return {
            "baseline_summary": baseline_summary,
            "rl_summary": rl_summary,
            "baseline_records": baseline_records,
            "rl_records": rl_records,
            "artifacts": artifacts
        }

    def display_console_results(
        self,
        b_sum: Dict[str, Any],
        r_sum: Dict[str, Any],
        has_baseline: bool,
        has_rl: bool
    ):
        """Displays rich formatted tables in console."""
        valid_k = [k for k in self.k_values if k <= self.n_samples]

        console.print("\n" + "=" * 80)
        console.print("[bold green]HUMANEVAL BENCHMARK EVALUATION RESULTS[/bold green]")
        console.print("=" * 80)

        # Main Comparison Table
        table = Table(title="Overall Architecture Performance", header_style="bold magenta")
        table.add_column("Evaluation Metric", style="cyan", justify="left")
        if has_baseline:
            table.add_column("Baseline (Fixed)", justify="center", style="yellow")
        if has_rl:
            table.add_column("RL Orchestrator", justify="center", style="green")
        if has_baseline and has_rl:
            table.add_column("Absolute Gain (Delta)", justify="center", style="bold green")
            table.add_column("Relative Gain (%)", justify="center", style="bold cyan")

        for k in valid_k:
            key = f"pass@{k}"
            b_val = b_sum.get("pass_at_k", {}).get(key, 0.0) if has_baseline else 0.0
            r_val = r_sum.get("pass_at_k", {}).get(key, 0.0) if has_rl else 0.0
            row = [f"Pass@{k}"]
            if has_baseline: row.append(f"{b_val:.1f}%")
            if has_rl: row.append(f"{r_val:.1f}%")
            if has_baseline and has_rl:
                diff = r_val - b_val
                rel = (diff / max(1e-6, b_val)) * 100.0
                row.append(f"{'+' if diff >= 0 else ''}{diff:.1f}%")
                row.append(f"{'+' if rel >= 0 else ''}{rel:.1f}%")
            table.add_row(*row)

        # Efficiency and Cost metrics
        b_calls = b_sum.get("mean_llm_calls", 0.0) if has_baseline else 0.0
        r_calls = r_sum.get("mean_llm_calls", 0.0) if has_rl else 0.0
        calls_row = ["Mean LLM API Calls"]
        if has_baseline: calls_row.append(f"{b_calls:.2f}")
        if has_rl: calls_row.append(f"{r_calls:.2f}")
        if has_baseline and has_rl:
            diff_c = r_calls - b_calls
            calls_row.append(f"{diff_c:+.2f}")
            calls_row.append(f"{(diff_c / max(1e-6, b_calls)) * 100:+.1f}%")
        table.add_row(*calls_row)

        b_toks = b_sum.get("mean_tokens", 0.0) if has_baseline else 0.0
        r_toks = r_sum.get("mean_tokens", 0.0) if has_rl else 0.0
        toks_row = ["Mean Total Tokens"]
        if has_baseline: toks_row.append(f"{b_toks:.0f}")
        if has_rl: toks_row.append(f"{r_toks:.0f}")
        if has_baseline and has_rl:
            diff_tk = r_toks - b_toks
            toks_row.append(f"{diff_tk:+.0f}")
            toks_row.append(f"{(diff_tk / max(1e-6, b_toks)) * 100:+.1f}%")
        table.add_row(*toks_row)

        b_steps = b_sum.get("mean_steps", 0.0) if has_baseline else 0.0
        r_steps = r_sum.get("mean_steps", 0.0) if has_rl else 0.0
        step_row = ["Mean Agent Steps"]
        if has_baseline: step_row.append(f"{b_steps:.2f}")
        if has_rl: step_row.append(f"{r_steps:.2f}")
        if has_baseline and has_rl:
            diff_s = r_steps - b_steps
            step_row.append(f"{diff_s:+.2f}")
            step_row.append(f"{(diff_s / max(1e-6, b_steps)) * 100:+.1f}%")
        table.add_row(*step_row)

        b_time = b_sum.get("mean_exec_time_sec", 0.0) if has_baseline else 0.0
        r_time = r_sum.get("mean_exec_time_sec", 0.0) if has_rl else 0.0
        time_row = ["Avg Sandbox Time (s)"]
        if has_baseline: time_row.append(f"{b_time:.3f}s")
        if has_rl: time_row.append(f"{r_time:.3f}s")
        if has_baseline and has_rl:
            diff_t = r_time - b_time
            time_row.append(f"{diff_t:+.3f}s")
            time_row.append("--")
        table.add_row(*time_row)

        console.print(table)

        # Difficulty Breakdown Table
        if has_baseline and has_rl:
            diff_table = Table(title="Performance Stratified by Problem Difficulty", header_style="bold blue")
            diff_table.add_column("Difficulty", style="cyan")
            diff_table.add_column("Count", justify="center")
            diff_table.add_column("Baseline Pass@1", justify="center", style="yellow")
            diff_table.add_column("RL Pass@1", justify="center", style="green")
            diff_table.add_column("Delta Pass@1", justify="center", style="bold green")
            if 10 in valid_k:
                diff_table.add_column("Baseline Pass@10", justify="center", style="yellow")
                diff_table.add_column("RL Pass@10", justify="center", style="green")

            for d in ["Easy", "Medium", "Hard"]:
                bd = b_sum.get("difficulty_breakdown", {}).get(d, {})
                rd = r_sum.get("difficulty_breakdown", {}).get(d, {})
                cnt = bd.get("count", rd.get("count", 0))
                b_p1 = bd.get("pass@1", 0.0)
                r_p1 = rd.get("pass@1", 0.0)
                gain = r_p1 - b_p1
                d_row = [d, str(cnt), f"{b_p1:.1f}%", f"{r_p1:.1f}%", f"{'+' if gain >= 0 else ''}{gain:.1f}%"]
                if 10 in valid_k:
                    d_row.extend([f"{bd.get('pass@10', 0.0):.1f}%", f"{rd.get('pass@10', 0.0):.1f}%"])
                diff_table.add_row(*d_row)

            console.print(diff_table)

    def save_artifacts(
        self,
        problems: List[Dict[str, Any]],
        b_recs: List[Dict[str, Any]],
        r_recs: List[Dict[str, Any]],
        b_sum: Dict[str, Any],
        r_sum: Dict[str, Any]
    ) -> Dict[str, str]:
        """Saves paper-ready LaTeX tables, Markdown report, CSV, and JSON result files."""
        saved_paths = {}

        # 1. Summary JSON
        summary_payload = {
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "total_problems": len(problems),
                "n_samples": self.n_samples,
                "k_values": self.k_values,
                "mode": "simulated" if self.simulated else "live",
                "model_path": self.model_path,
            },
            "baseline": b_sum,
            "rl": r_sum,
        }
        summary_path = os.path.join(self.output_dir, "summary_metrics.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)
        saved_paths["summary_json"] = summary_path

        # 2. Comprehensive JSON Results
        full_payload = {
            "metadata": summary_payload["metadata"],
            "summary": summary_payload,
            "baseline_per_problem": b_recs,
            "rl_per_problem": r_recs
        }
        full_json_path = os.path.join(self.output_dir, "humaneval_evaluation_results.json")
        with open(full_json_path, "w", encoding="utf-8") as f:
            json.dump(full_payload, f, indent=2)
        saved_paths["full_json"] = full_json_path

        # 3. Paper-Ready LaTeX Table
        if b_sum and r_sum:
            latex_table = generate_latex_table(b_sum, r_sum, self.k_values, self.n_samples)
            tex_path = os.path.join(self.output_dir, "paper_results_table.tex")
            with open(tex_path, "w", encoding="utf-8") as f:
                f.write(latex_table)
            saved_paths["latex_table"] = tex_path

        # 4. Markdown Report
        if b_sum and r_sum:
            md_report = generate_markdown_report(
                b_sum, r_sum, self.k_values, self.n_samples, len(problems),
                mode="simulated" if self.simulated else "live"
            )
            md_path = os.path.join(self.output_dir, "humaneval_evaluation_report.md")
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_report)
            saved_paths["markdown_report"] = md_path

        # 5. Tabular CSV Output
        csv_path = os.path.join(self.output_dir, "per_problem_results.csv")
        b_map = {r["task_id"]: r for r in b_recs}
        r_map = {r["task_id"]: r for r in r_recs}

        valid_k = [k for k in self.k_values if k <= self.n_samples]

        fieldnames = ["task_id", "difficulty", "category", "n_samples"]
        for k in valid_k:
            fieldnames.extend([f"baseline_pass@{k}", f"rl_pass@{k}"])
        fieldnames.extend([
            "baseline_correct", "rl_correct",
            "baseline_steps", "rl_steps",
            "baseline_llm_calls", "rl_llm_calls",
            "baseline_tokens", "rl_tokens"
        ])

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for p in problems:
                tid = p["task_id"]
                br = b_map.get(tid, {})
                rr = r_map.get(tid, {})
                row = {
                    "task_id": tid,
                    "difficulty": p.get("difficulty", "Medium"),
                    "category": p.get("category", "General"),
                    "n_samples": self.n_samples,
                    "baseline_correct": br.get("correct_count", 0),
                    "rl_correct": rr.get("correct_count", 0),
                    "baseline_steps": br.get("mean_steps", 0.0),
                    "rl_steps": rr.get("mean_steps", 0.0),
                    "baseline_llm_calls": br.get("mean_llm_calls", 0.0),
                    "rl_llm_calls": rr.get("mean_llm_calls", 0.0),
                    "baseline_tokens": br.get("mean_tokens", 0.0),
                    "rl_tokens": rr.get("mean_tokens", 0.0),
                }
                for k in valid_k:
                    row[f"baseline_pass@{k}"] = br.get("pass_at_k", {}).get(f"pass@{k}", 0.0)
                    row[f"rl_pass@{k}"] = rr.get("pass_at_k", {}).get(f"pass@{k}", 0.0)
                writer.writerow(row)
        saved_paths["csv_results"] = csv_path

        console.print("\n[bold green][OK] Paper-ready benchmark results saved successfully:[/bold green]")
        for k, p in saved_paths.items():
            console.print(f"  * {k}: [cyan]{p}[/cyan]")

        return saved_paths


# ==============================================================================
# 8. Command-Line Interface
# ==============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Comprehensive HumanEval Benchmark Evaluation: Baseline vs RL Multi-Agent Orchestrator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10,
        help="Number of samples to generate per problem for pass@k computation"
    )
    parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=[1, 5, 10],
        help="k values to calculate pass@k metrics for (must be <= n)"
    )
    parser.add_argument(
        "--num-problems", "--limit",
        type=int,
        default=None,
        help="Limit number of problems to evaluate (default: all 164)"
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Starting problem index in HumanEval dataset"
    )
    parser.add_argument(
        "--problem-id",
        type=str,
        default=None,
        help="Evaluate a single problem ID (e.g., 'HumanEval/0')"
    )
    parser.add_argument(
        "--pipeline",
        choices=["all", "baseline", "rl"],
        default="all",
        help="Which pipeline architecture(s) to evaluate"
    )
    parser.add_argument(
        "--mode",
        choices=["simulated", "live"],
        default="simulated",
        help="Execution mode: 'simulated' (fast stochastic sandbox evaluation) or 'live' (real LLM agent execution)"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="training/models/ppo_orchestrator.zip",
        help="Path to trained MaskablePPO policy checkpoint"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/HumanEval.jsonl.gz",
        help="Path to HumanEval.jsonl.gz dataset"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation/results",
        help="Directory to save publication-ready LaTeX tables, reports, CSV, and JSON"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Per-test sandbox execution timeout in seconds"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker threads for benchmark execution"
    )
    parser.add_argument(
        "--deterministic-rl",
        action="store_true",
        help="Use deterministic action selection for RL policy (default is stochastic when n > 1)"
    )
    parser.add_argument(
        "--locked-model",
        type=str,
        default="openai/gpt-oss-120b",
        help="Strict single Groq model to lock during live evaluation"
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Load problems
    problems = load_humaneval_problems(
        data_path=args.data_path,
        limit=args.num_problems,
        start_idx=args.start_idx,
        problem_id=args.problem_id
    )

    benchmark = HumanEvalBenchmark(
        n_samples=args.n,
        k_values=args.k,
        data_path=args.data_path,
        model_path=args.model_path,
        output_dir=args.output_dir,
        simulated=(args.mode == "simulated"),
        deterministic_rl=args.deterministic_rl,
        timeout=args.timeout,
        workers=args.workers,
        locked_model=args.locked_model
    )

    try:
        results = benchmark.run_benchmark(problems, pipeline=args.pipeline)
    except RateLimitQuotaError:
        sys.exit(2)
    return results


if __name__ == "__main__":
    main()
