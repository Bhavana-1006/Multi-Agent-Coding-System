"""
Phase 1: Trajectory Collection Script for Offline RL Training.

Collects real multi-agent execution trajectories using live LLM agents
on benchmark problems (HumanEval) and saves the transitions to a local cache.
Each trajectory records observation, action, action_mask, next_observation,
reward, done, and detailed step metadata.
"""

import os
import sys
import json
import gzip
import time
import argparse
from typing import List, Dict, Any, Optional
import numpy as np
from tqdm import tqdm

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from orchestrator.rl_orchestrator import MultiAgentCodingEnv
from llm.client import client

def load_humaneval_problems(
    data_path: str = "data/HumanEval.jsonl.gz",
    num_problems: Optional[int] = None,
    start_idx: int = 0
) -> List[Dict[str, Any]]:
    """
    Loads and parses problems from HumanEval.jsonl.gz.

    Args:
        data_path: Path to the gzipped JSONL file.
        num_problems: Maximum number of problems to load.
        start_idx: Starting index in the problem list.

    Returns:
        List of formatted problem dictionaries for MultiAgentCodingEnv.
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

    # Slice problems
    selected = raw_problems[start_idx:]
    if num_problems is not None:
        selected = selected[:num_problems]

    formatted_problems = []
    for item in selected:
        task_id = item.get("task_id", "HumanEval/unknown")
        prompt = item.get("prompt", "")
        test_code = item.get("test", "")
        entry_point = item.get("entry_point", "")
        canonical_solution = item.get("canonical_solution", "")

        formatted_problems.append({
            "id": task_id,
            "requirement": prompt,
            "test_code": test_code,
            "entry_point": entry_point,
            "prompt": prompt,
            "canonical_solution": canonical_solution
        })

    return formatted_problems

def select_action(
    env: MultiAgentCodingEnv,
    action_mask: np.ndarray,
    strategy: str = "expert",
    model: Optional[Any] = None,
    epsilon: float = 0.2
) -> int:
    """
    Selects the next action given the current environment state and action mask.

    Strategies:
    - 'expert': Follows the canonical software development pipeline:
                Plan -> Retrieve -> Code -> Test -> [Error Analysis -> Self Repair -> Test]* -> Review -> Terminate.
    - 'hybrid': Epsilon-greedy exploration over valid actions to expose the RL policy
                to sub-optimal actions and recovery trajectories.
    - 'model': Uses a trained MaskablePPO policy with action_masks.
    """
    valid_actions = np.where(action_mask)[0]
    if len(valid_actions) == 0:
        return 7  # Fallback to Terminate

    # 1. Model policy
    if strategy == "model" and model is not None:
        try:
            obs = env.current_state.to_feature_vector()
            action, _ = model.predict(obs, action_masks=action_mask, deterministic=False)
            return int(action)
        except Exception:
            pass

    # 2. Hybrid (epsilon-greedy exploration)
    if strategy == "hybrid" and np.random.rand() < epsilon:
        return int(np.random.choice(valid_actions))

    # 3. Expert software engineering pipeline
    state = env.current_state
    has_code = bool(state.code and state.code.strip())
    has_plan = bool(state.plan and len(state.plan) > 0)
    has_retrieval = bool(state.retrieved_context)
    has_review = bool(state.review_feedback is not None)
    tests_passed = bool(state.test_result and state.test_result.passed)
    tests_failed = bool(state.test_result and not state.test_result.passed and state.test_result.total_tests > 0)
    has_error_diag = bool(state.error_analysis and len(state.error_analysis.strip()) > 0)

    if tests_passed:
        if action_mask[7]:
            # If review is already done or optional, terminate
            if not has_review and action_mask[3]:
                return 3  # Review
            return 7  # Terminate

    if tests_failed:
        if not has_error_diag and action_mask[5]:
            return 5  # Error Analysis
        elif action_mask[6]:
            return 6  # Self Repair
        elif action_mask[4]:
            return 4  # Test

    if not has_plan and action_mask[0]:
        return 0  # Planning
    if not has_retrieval and action_mask[1]:
        return 1  # Retrieval
    if not has_code and action_mask[2]:
        return 2  # Coding
    if has_code and action_mask[4]:
        return 4  # Testing
    if action_mask[3] and not has_review:
        return 3  # Review

    # Fallback to first valid action
    for preferred in [0, 1, 2, 4, 5, 6, 3, 7]:
        if action_mask[preferred]:
            return preferred

    return int(valid_actions[0])

def collect_trajectories(
    num_problems: int = 30,
    start_idx: int = 0,
    data_path: str = "data/HumanEval.jsonl.gz",
    output_dir: str = "training/trajectory_cache",
    strategy: str = "expert",
    max_steps: int = 8,
    overwrite: bool = False,
    cost_per_1m_tokens: float = 0.50
) -> Dict[str, Any]:
    """
    Executes live multi-agent pipelines across benchmark problems and caches trajectories.
    """
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(PROJECT_ROOT, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    problems = load_humaneval_problems(data_path=data_path, num_problems=num_problems, start_idx=start_idx)
    print(f"Loaded {len(problems)} HumanEval problems (start_idx={start_idx}, total={len(problems)})")
    print(f"Saving trajectories to: {output_dir}")
    print(f"Strategy: {strategy.upper()} | Live LLM Agents: True | Max Steps: {max_steps}")

    # Optional model loading if model strategy requested
    model = None
    if strategy == "model":
        try:
            from sb3_contrib import MaskablePPO
            model_path = os.path.join(PROJECT_ROOT, "training", "models", "ppo_orchestrator.zip")
            if os.path.exists(model_path):
                model = MaskablePPO.load(model_path)
                print(f"Loaded MaskablePPO policy from: {model_path}")
        except Exception as e:
            print(f"[Notice] Could not load model for 'model' strategy: {e}. Falling back to expert.")

    # Initialize Environment in live execution mode (simulated=False)
    env = MultiAgentCodingEnv(problems=problems, max_steps=max_steps, simulated=False)

    collected_count = 0
    skipped_count = 0
    failed_count = 0
    passed_count = 0
    total_tokens_all = 0
    total_transitions_all = 0

    progress_bar = tqdm(problems, desc="Collecting Trajectories", unit="problem")

    for prob in progress_bar:
        prob_id = prob["id"]
        safe_filename = prob_id.replace("/", "_") + ".json"
        out_filepath = os.path.join(output_dir, safe_filename)

        if os.path.exists(out_filepath) and not overwrite:
            skipped_count += 1
            progress_bar.set_postfix({"status": "cached", "collected": collected_count, "skipped": skipped_count})
            continue

        # Reset per-problem token tracking
        if hasattr(client, "reset_token_usage"):
            client.reset_token_usage()
        problem_tokens_start = getattr(client, "total_tokens_used", 0)

        transitions = []
        try:
            obs, info = env.reset(options={"problem": prob})
            done = False
            step = 0

            while not done and step < max_steps:
                action_mask = env.get_action_mask()
                obs_before = [round(float(x), 4) for x in obs]

                action = select_action(env=env, action_mask=action_mask, strategy=strategy, model=model)

                step_tokens_start = getattr(client, "total_tokens_used", 0)
                next_obs, reward, terminated, truncated, step_info = env.step(action)
                step_tokens_end = getattr(client, "total_tokens_used", 0)
                step_tokens = max(0, step_tokens_end - step_tokens_start)

                done = bool(terminated or truncated)
                agent_name = env.ACTION_MAP.get(action, "Unknown")

                # Build step metadata
                test_res = env.current_state.test_result if env.current_state else None
                test_summary = None
                if test_res:
                    test_summary = {
                        "passed": bool(test_res.passed),
                        "total_tests": int(test_res.total_tests),
                        "failed_tests": int(test_res.failed_tests),
                        "error_type": str(test_res.error_type) if test_res.error_type else None
                    }

                code_snippet = None
                if env.current_state and env.current_state.code:
                    code_raw = env.current_state.code
                    code_snippet = (code_raw[:250] + "...") if len(code_raw) > 250 else code_raw

                transition_entry = {
                    "step": step,
                    "observation": obs_before,
                    "action": int(action),
                    "action_mask": [int(m) for m in action_mask],
                    "next_observation": [round(float(x), 4) for x in next_obs],
                    "reward": round(float(reward), 4),
                    "done": done,
                    "info": {
                        "problem_id": prob_id,
                        "agent_name": agent_name,
                        "tokens_used": step_tokens,
                        "code_produced": code_snippet,
                        "test_results": test_summary
                    }
                }
                transitions.append(transition_entry)

                obs = next_obs
                step += 1

            final_state = env.current_state
            final_passed = bool(final_state.test_result and final_state.test_result.passed) if final_state else False
            if final_passed:
                passed_count += 1

            problem_tokens_total = getattr(client, "total_tokens_used", 0)
            total_tokens_all += problem_tokens_total
            total_transitions_all += len(transitions)

            trajectory_record = {
                "problem_id": prob_id,
                "transitions": transitions,
                "total_steps": len(transitions),
                "final_passed": final_passed,
                "tokens_used": problem_tokens_total
            }

            with open(out_filepath, "w", encoding="utf-8") as out_f:
                json.dump(trajectory_record, out_f, indent=2)

            collected_count += 1
            est_cost = (total_tokens_all / 1_000_000.0) * cost_per_1m_tokens
            progress_bar.set_postfix({
                "collected": collected_count,
                "passed": passed_count,
                "tokens": total_tokens_all,
                "cost": f"${est_cost:.4f}"
            })

        except Exception as exc:
            failed_count += 1
            print(f"\n[Warning] Failed trajectory collection for {prob_id}: {exc}. Skipping problem.")
            continue

    total_cost_usd = (total_tokens_all / 1_000_000.0) * cost_per_1m_tokens
    summary = {
        "problems_attempted": len(problems),
        "trajectories_collected": collected_count,
        "trajectories_skipped": skipped_count,
        "problems_failed": failed_count,
        "problems_passed": passed_count,
        "pass_rate": round(passed_count / max(1, collected_count) * 100, 2),
        "total_transitions": total_transitions_all,
        "total_tokens_used": total_tokens_all,
        "estimated_cost_usd": round(total_cost_usd, 6),
        "output_directory": output_dir
    }

    print("\n" + "=" * 60)
    print("TRAJECTORY COLLECTION SUMMARY")
    print("=" * 60)
    print(f"Problems Attempted:     {summary['problems_attempted']}")
    print(f"Trajectories Saved:     {summary['trajectories_collected']}")
    print(f"Trajectories Cached:    {summary['trajectories_skipped']}")
    print(f"Problems Failed/Error:  {summary['problems_failed']}")
    print(f"Final Passed Solutions: {summary['problems_passed']} ({summary['pass_rate']}%)")
    print(f"Total Transitions:      {summary['total_transitions']}")
    print(f"Total Tokens Used:      {summary['total_tokens_used']:,}")
    print(f"Estimated Cost:         ${summary['estimated_cost_usd']:.4f} USD")
    print(f"Cache Location:         {summary['output_directory']}")
    print("=" * 60)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect real multi-agent coding trajectories for offline RL.")
    parser.add_argument("--num-problems", type=int, default=30, help="Number of problems to process (default: 30)")
    parser.add_argument("--start-idx", type=int, default=0, help="Starting index in HumanEval dataset (default: 0)")
    parser.add_argument("--data-path", type=str, default="data/HumanEval.jsonl.gz", help="Path to HumanEval.jsonl.gz")
    parser.add_argument("--output-dir", type=str, default="training/trajectory_cache", help="Output directory for trajectories")
    parser.add_argument("--strategy", type=str, choices=["expert", "hybrid", "model"], default="expert", help="Action selection strategy")
    parser.add_argument("--max-steps", type=int, default=8, help="Maximum steps per episode")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing trajectory files")
    parser.add_argument("--cost-per-1m-tokens", type=float, default=0.50, help="Cost per 1M tokens in USD (default: $0.50)")
    args = parser.parse_args()

    collect_trajectories(
        num_problems=args.num_problems,
        start_idx=args.start_idx,
        data_path=args.data_path,
        output_dir=args.output_dir,
        strategy=args.strategy,
        max_steps=args.max_steps,
        overwrite=args.overwrite,
        cost_per_1m_tokens=args.cost_per_1m_tokens
    )
