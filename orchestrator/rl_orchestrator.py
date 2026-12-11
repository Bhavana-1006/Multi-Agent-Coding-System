import os
import glob
import json
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Dict, Any, Tuple, List

from schemas.state import ProjectState, RequirementSpec, ReviewResult, TestExecutionResult
from Agents.requirement_analyzer import RequirementAnalyzerAgent
from Agents.planning_agent import PlanningAgent
from Agents.retrieval_agent import RetrievalAgent
from Agents.coding_agent import CodingAgent
from Agents.review_agent import ReviewAgent
from Agents.testing_agent import TestingAgent
from Agents.error_analysis_agent import ErrorAnalysisAgent
from Agents.self_repair_agent import SelfRepairAgent
from utils.config import get_section
from utils.cost_tracker import cost_tracker

class MultiAgentCodingEnv(gym.Env):
    """
    Gymnasium Environment for RL Orchestration of Multi-Agent Software Development.
    Supports live LLM agent execution, strict action masking, and fast simulated training mode.
    """
    metadata = {"render_modes": ["human"]}

    ACTION_MAP = {
        0: "PlanningAgent",
        1: "RetrievalAgent",
        2: "CodingAgent",
        3: "ReviewAgent",
        4: "TestingAgent",
        5: "ErrorAnalysisAgent",
        6: "SelfRepairAgent",
        7: "Terminate"
    }

    def __init__(
        self,
        problems: Optional[List[Dict[str, str]]] = None,
        max_steps: Optional[int] = None,
        simulated: bool = False,
        cached: bool = False,
        trajectory_cache_dir: Optional[str] = None,
        cost_aware: Optional[bool] = None,
        cost_weight: Optional[float] = None,
        max_repairs: Optional[int] = None,
    ):
        super().__init__()

        orch_cfg = get_section("orchestrator")
        self.max_steps = int(max_steps if max_steps is not None else orch_cfg.get("max_steps", 8))
        self.max_repairs = int(max_repairs if max_repairs is not None else orch_cfg.get("max_repairs", 3))
        self.simulated = simulated
        self.cached = cached
        self.cost_aware = bool(cost_aware if cost_aware is not None else orch_cfg.get("cost_aware", True))
        self.cost_weight = float(cost_weight if cost_weight is not None else orch_cfg.get("cost_weight", 0.5))
        raw_factors = orch_cfg.get("llm_cost_factors", {})
        default_factors = {0: 0.5, 1: 0.0, 2: 1.0, 3: 0.4, 4: 0.0, 5: 0.6, 6: 1.0}
        self.llm_cost_factors = {
            act_id: float(raw_factors.get(name, default_factors.get(act_id, 0.0)))
            for act_id, name in self.ACTION_MAP.items()
            if act_id != 7
        }
        self.trajectory_cache_dir = trajectory_cache_dir or os.path.abspath(
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "training", "trajectory_cache")
        )
        self.problems = problems or [
            {
                "id": "prob_001",
                "requirement": "Write a python function `is_palindrome(s: str) -> bool` that returns True if a given string is a palindrome, ignoring casing and non-alphanumeric characters, and False otherwise.",
                "test_code": "assert is_palindrome('A man, a plan, a canal: Panama') == True\nassert is_palindrome('race a car') == False\nassert is_palindrome('') == True\nassert is_palindrome('0P') == False"
            },
            {
                "id": "prob_002",
                "requirement": "Write a python function `two_sum(nums: list[int], target: int) -> list[int]` that returns the indices of the two numbers such that they add up to target. Assume exactly one solution exists.",
                "test_code": "assert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]\nassert two_sum([3, 3], 6) == [0, 1]"
            },
            {
                "id": "prob_003",
                "requirement": "Write a python function `fibonacci(n: int) -> int` that returns the n-th Fibonacci number where fibonacci(0) = 0 and fibonacci(1) = 1.",
                "test_code": "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(5) == 5\nassert fibonacci(10) == 55"
            }
        ]
        
        # 15-dimensional observation vector describing project state
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(15,),
            dtype=np.float32
        )
        
        # 8 discrete actions (7 agents + 1 termination action)
        self.action_space = spaces.Discrete(8)
        
        # Initialize live agents
        self.req_analyzer = RequirementAnalyzerAgent()
        self.agents = {
            0: PlanningAgent(),
            1: RetrievalAgent(),
            2: CodingAgent(),
            3: ReviewAgent(),
            4: TestingAgent(),
            5: ErrorAnalysisAgent(),
            6: SelfRepairAgent(),
        }
        
        self.current_state: Optional[ProjectState] = None
        self.current_problem_idx: int = 0

        # Cached mode trajectories and statistics
        self._cached_trajectories: List[Dict[str, Any]] = []
        self._cached_transitions: List[Dict[str, Any]] = []
        self._cached_step: int = 0
        self.cached_mean_reward: float = 3.82
        self.sim_baseline_mean_reward: float = 3.2

        if self.cached:
            self._load_cached_trajectories()

    def _load_cached_trajectories(self) -> None:
        """
        Loads all cached trajectory JSON files into memory on init for fast reset.
        Computes summary statistics (such as mean reward) across all cached transitions.
        """
        self._cached_trajectories = []
        if os.path.exists(self.trajectory_cache_dir):
            json_files = glob.glob(os.path.join(self.trajectory_cache_dir, "*.json"))
            for jf in json_files:
                try:
                    with open(jf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        transitions = data.get("transitions", [])
                        if transitions and len(transitions) > 0:
                            self._cached_trajectories.append(data)
                except Exception as e:
                    print(f"[Warning] Failed loading cached trajectory {jf}: {e}")

        rewards = []
        for traj in self._cached_trajectories:
            for t in traj.get("transitions", []):
                if "reward" in t:
                    rewards.append(float(t["reward"]))

        if rewards:
            self.cached_mean_reward = float(np.mean(rewards))
        print(f"[MultiAgentCodingEnv] Loaded {len(self._cached_trajectories)} cached trajectories from {self.trajectory_cache_dir}. (Mean reward: {self.cached_mean_reward:.4f})")

    def get_action_mask(self) -> np.ndarray:
        """
        Computes strict validity mask for the 8 actions given the current state.
        [Plan, Retrieve, Code, Review, Test, AnalyzeError, Repair, Terminate]
        Returns a boolean numpy array of shape (8,) for ActionMasker and MaskablePPO.
        """
        if self.cached and hasattr(self, "_cached_transitions") and self._cached_transitions:
            if self._cached_step < len(self._cached_transitions):
                cached_mask = self._cached_transitions[self._cached_step].get("action_mask")
                if cached_mask is not None:
                    return np.array(cached_mask, dtype=bool)

        # MaskablePPO integrates action masking into policy training, unlike standard PPO where masks are only applied post-hoc at inference
        mask = np.zeros(8, dtype=bool)
        if self.current_state is None:
            mask[:] = True
            return mask
            
        s = self.current_state
        has_code = bool(s.code and s.code.strip())
        has_plan = bool(s.plan and len(s.plan) > 0)
        has_retrieval = bool(s.retrieved_context)
        has_review = bool(s.review_feedback is not None)
        tests_passed = bool(s.test_result and s.test_result.passed)
        tests_failed = bool(s.test_result and not s.test_result.passed and s.test_result.total_tests > 0)
        has_error_diag = bool(s.error_analysis and len(s.error_analysis.strip()) > 0)

        if tests_passed:
            # Code is already verified! Only review (optional) or terminate are valid.
            if not has_review:
                mask[3] = True  # Review
            mask[7] = True  # Terminate
            return mask

        if tests_failed:
            # If max repair attempts reached, allow termination to prevent infinite loops
            if s.repair_attempt_count >= self.max_repairs:
                mask[7] = True
                return mask
            # Re-testing the exact same failing code is FORBIDDEN.
            # Must perform Error Analysis -> Self Repair.
            if not has_error_diag:
                mask[5] = True  # Error Analysis
            else:
                mask[6] = True  # Self Repair
            return mask

        # Initial / developing stage (tests not passed yet):
        if not has_plan:
            mask[0] = True  # Plan
        if not has_retrieval:
            mask[1] = True  # Retrieve
        if not has_code:
            mask[2] = True  # Code
        else:
            # Has code, but untested
            mask[4] = True  # Test
            if not has_review:
                mask[3] = True  # Review

        if not np.any(mask):
            mask[4] = True
            mask[7] = True
            
        return mask

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        if self.cached:
            if not self._cached_trajectories:
                raise RuntimeError(f"No cached trajectories found in {self.trajectory_cache_dir}")

            if options and "trajectory_idx" in options:
                traj_idx = options["trajectory_idx"] % len(self._cached_trajectories)
            elif options and "problem" in options and "id" in options["problem"]:
                target_id = options["problem"]["id"]
                matching = [i for i, t in enumerate(self._cached_trajectories) if t.get("problem_id") == target_id]
                traj_idx = matching[0] if matching else np.random.randint(0, len(self._cached_trajectories))
            else:
                traj_idx = np.random.randint(0, len(self._cached_trajectories))

            chosen_traj = self._cached_trajectories[traj_idx]
            self._cached_transitions = list(chosen_traj.get("transitions", []))
            self._cached_step = 0

            problem_id = chosen_traj.get("problem_id", f"cached_{traj_idx}")
            prob = next((p for p in self.problems if p.get("id") == problem_id), None)
            req_text = prob.get("requirement", f"Problem {problem_id}") if prob else f"Problem {problem_id}"
            test_code = prob.get("test_code") or prob.get("test") or "" if prob else ""
            difficulty = prob.get("difficulty", "Medium") if prob else "Medium"

            self.current_state = ProjectState(
                raw_requirement=req_text,
                test_code=test_code,
                max_steps=self.max_steps,
                difficulty=difficulty
            )
            self.current_state.structured_requirement = RequirementSpec(
                summary=f"Cached problem {problem_id}",
                inputs=["arg1"],
                outputs=["res"]
            )
            self.current_state.action_history.append("RequirementAnalyzer")
            self.current_state.step_count = 1
            self._sim_bug_present = False
            self._sim_is_syntax_error = False

            raw_obs = self._cached_transitions[0]["observation"]
            obs = np.array(raw_obs, dtype=np.float32)
            if len(obs) < 15:
                obs = np.pad(obs, (0, 15 - len(obs)), constant_values=0.0)
            elif len(obs) > 15:
                obs = obs[:15]

            info = {
                "problem_id": problem_id,
                "step_count": 0,
                "action_mask": self.get_action_mask()
            }
            return obs, info
        
        if options and "problem" in options:
            prob = options["problem"]
        else:
            self.current_problem_idx = np.random.randint(0, len(self.problems))
            prob = self.problems[self.current_problem_idx]
            
        self.current_state = ProjectState(
            raw_requirement=prob["requirement"],
            test_code=prob.get("test_code") or prob.get("test") or "",
            max_steps=self.max_steps,
            difficulty=prob.get("difficulty", "Medium")
        )
        
        self._sim_bug_present = False
        self._sim_is_syntax_error = False
        
        if self.simulated:
            self.current_state.structured_requirement = RequirementSpec(
                summary="Simulated problem requirement",
                inputs=["arg1"],
                outputs=["res"]
            )
            self.current_state.action_history.append("RequirementAnalyzer")
            self.current_state.step_count = 1
        else:
            self.current_state = self.req_analyzer.run(self.current_state)
            
        obs = self.current_state.to_feature_vector()
        info = {
            "requirement": self.current_state.raw_requirement,
            "step_count": self.current_state.step_count,
            "action_mask": self.get_action_mask()
        }
        return obs, info

    def _simulated_step(self, action: int) -> ProjectState:
        s = self.current_state
        action_name = self.ACTION_MAP[action]
        s.action_history.append(action_name)
        s.step_count += 1
        
        if action == 0:  # Planning
            s.plan = ["Step 1: Parse input", "Step 2: Compute solution", "Step 3: Return result"]
        elif action == 1:  # Retrieval
            s.retrieved_context = "Relevant library algorithm documentation snippet."
        elif action == 2:  # Coding
            s.code = "def solution(): return True"
            s.test_result = None
            
            # Base defect rate conditioned on difficulty
            diff = (s.difficulty or "medium").lower()
            if diff == "easy":
                base_defect_rate = 0.35
            elif diff == "hard":
                base_defect_rate = 0.65
            else:
                base_defect_rate = 0.50
                
            # Planning and Retrieval reduce defect likelihood
            if s.plan and len(s.plan) > 0:
                base_defect_rate -= 0.15
            if s.retrieved_context and len(s.retrieved_context) > 0:
                base_defect_rate -= 0.10
                
            base_defect_rate = max(0.10, min(0.85, base_defect_rate))
            self._sim_bug_present = bool(np.random.rand() < base_defect_rate)
            self._sim_is_syntax_error = bool(self._sim_bug_present and np.random.rand() < 0.20)
            
        elif action == 3:  # Review
            s.review_feedback = ReviewResult(quality_score=0.95, passed_review=True)
        elif action == 4:  # Testing
            if s.code:
                if not (s.test_code and s.test_code.strip()):
                    s.test_code = "assert True"
                if getattr(self, "_sim_bug_present", False):
                    if getattr(self, "_sim_is_syntax_error", False):
                        s.test_result = TestExecutionResult(
                            passed=False,
                            total_tests=1,
                            passed_tests=0,
                            failed_tests=1,
                            stderr="SyntaxError: invalid syntax on line 12",
                            error_type="SyntaxError"
                        )
                    else:
                        s.test_result = TestExecutionResult(
                            passed=False,
                            total_tests=5,
                            passed_tests=3,
                            failed_tests=2,
                            stderr="AssertionError: Condition evaluated to False on boundary case",
                            error_type="AssertionError"
                        )
                else:
                    s.test_result = TestExecutionResult(passed=True, total_tests=5, passed_tests=5, failed_tests=0)
            else:
                s.test_result = TestExecutionResult(passed=False, total_tests=1, failed_tests=1, error_type="MissingCode")
        elif action == 5:  # Error Analysis
            err_type = "SyntaxError" if getattr(self, "_sim_is_syntax_error", False) else "AssertionError"
            s.error_analysis = f"Diagnosed root cause: {err_type} in boundary handling logic."
        elif action == 6:  # Self Repair
            s.code = "def solution_repaired(): return True"
            s.test_result = None
            s.error_analysis = None
            s.repair_attempt_count += 1
            
            # Self Repair successfully resolves defects 85% of the time (95% for syntax errors)
            success_rate = 0.95 if getattr(self, "_sim_is_syntax_error", False) else 0.85
            self._sim_bug_present = bool(np.random.rand() > success_rate)
            self._sim_is_syntax_error = False
            
        return s

    def _execute_step(self, action: int, simulated: bool = True) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action_name = self.ACTION_MAP.get(action, "Unknown")
        reward = -0.1  # Minimal step penalty for finding short paths
        terminated = False
        truncated = False
        
        s = self.current_state
        has_code = bool(s.code and s.code.strip())
        has_plan = bool(s.plan and len(s.plan) > 0)
        has_retrieval = bool(s.retrieved_context)
        tests_passed = bool(s.test_result and s.test_result.passed)
        tests_failed = bool(s.test_result and not s.test_result.passed and s.test_result.total_tests > 0)
        
        # Action 7: Terminate / Submit Solution
        if action == 7:
            s.action_history.append("Terminate")
            s.step_count += 1
            terminated = True
            
            if tests_passed:
                reward += 10.0  # Big reward for verified passing solution
                # Bonus for efficient 1-shot pass (no repairs needed)
                if s.repair_attempt_count == 0:
                    reward += 3.0
                if s.review_feedback:
                    reward += 2.0 * s.review_feedback.quality_score
            else:
                reward -= 15.0  # Strong negative penalty for submitting without passing tests
                
            obs = s.to_feature_vector()
            info = {
                "action": action_name,
                "passed": tests_passed,
                "history": s.action_history,
                "action_mask": self.get_action_mask()
            }
            return obs, reward, terminated, truncated, info

        # Repetition and Illegal Action Penalties
        if action == 0:  # Planning
            if has_plan: reward -= 5.0
            else: reward += 1.5
        elif action == 1:  # Retrieval
            if has_retrieval: reward -= 5.0
            else: reward += 0.8
        elif action == 2:  # Coding
            if tests_passed: reward -= 5.0
            elif has_code and not tests_failed: reward -= 3.0
            else: reward += 2.0
        elif action == 3:  # Review
            if not has_code: reward -= 5.0
            elif s.review_feedback is not None: reward -= 3.0
            else: reward += 1.0
        elif action == 4:  # Testing
            if not has_code: reward -= 5.0
            elif tests_passed: reward -= 3.0
            elif tests_failed: reward -= 5.0  # Cannot re-test failed code without repair
            else: reward += 2.0
        elif action == 5:  # Error Analysis
            if not tests_failed: reward -= 5.0
            else: reward += 2.0
        elif action == 6:  # Self Repair
            if not tests_failed: reward -= 5.0
            else:
                reward += 2.5
                if s.repair_attempt_count > 2:
                    reward -= 2.0  # Penalize repetitive repair thrashing

        # Cost-Aware Penalty for LLM API Invocations
        if self.cost_aware:
            testing_synthesizes = (
                action == 4
                and has_code
                and not (s.test_code and s.test_code.strip())
            )
            cost_factor = (
                0.5 if testing_synthesizes else self.llm_cost_factors.get(action, 0.0)
            )
            cost_penalty = cost_factor * self.cost_weight
            reward -= cost_penalty

            if action in (0, 2, 3, 5, 6) or testing_synthesizes:
                s.llm_calls_count += 1
                if simulated:
                    sim_agent_name = "TestingAgent_Synthesizing" if testing_synthesizes else action_name
                    call_rec = cost_tracker.simulate_agent_call(sim_agent_name)
                    s.total_tokens += call_rec.total_tokens
                    s.cost_usd += call_rec.cost_usd

        # Execute agent (Simulated or Live)
        if simulated:
            self.current_state = self._simulated_step(action)
        else:
            agent = self.agents[action]
            self.current_state = agent.run(self.current_state)
            
        # Post-action test execution reward adjustments
        if action == 4:
            if self.current_state.test_result and self.current_state.test_result.passed:
                if self.current_state.repair_attempt_count > 0:
                    reward += 5.0  # Big reward for successfully repairing and passing tests!
                else:
                    reward += 4.0
            elif self.current_state.test_result and not self.current_state.test_result.passed:
                reward -= 1.5

        # Check step count timeout
        if self.current_state.step_count >= self.max_steps:
            truncated = True
            reward -= 5.0

        self.current_state.total_reward += reward
        obs = self.current_state.to_feature_vector()
        info = {
            "action": action_name,
            "passed": bool(self.current_state.test_result.passed) if self.current_state.test_result else False,
            "step": self.current_state.step_count,
            "history": self.current_state.action_history,
            "action_mask": self.get_action_mask(),
            "llm_calls": self.current_state.llm_calls_count,
            "cost_usd": self.current_state.cost_usd,
            "total_tokens": self.current_state.total_tokens
        }
        
        return obs, reward, terminated, truncated, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.current_state is None:
            raise RuntimeError("Environment must be reset before stepping.")

        if self.cached:
            if not hasattr(self, "_cached_transitions") or not self._cached_transitions:
                return self._execute_step(action, simulated=True)

            if self._cached_step >= len(self._cached_transitions):
                obs = self.current_state.to_feature_vector() if self.current_state else np.zeros(15, dtype=np.float32)
                return obs, 0.0, True, False, {"done": True, "action_mask": self.get_action_mask()}

            cached_trans = self._cached_transitions[self._cached_step]
            cached_action = cached_trans["action"]

            if action == cached_action:
                # Action matches cached action: return exact cached values
                if self.current_state is not None:
                    self._simulated_step(action)

                raw_next_obs = cached_trans["next_observation"]
                next_obs = np.array(raw_next_obs, dtype=np.float32)
                if len(next_obs) < 15:
                    next_obs = np.pad(next_obs, (0, 15 - len(next_obs)), constant_values=0.0)
                elif len(next_obs) > 15:
                    next_obs = next_obs[:15]

                reward = float(cached_trans["reward"])
                done = bool(cached_trans["done"])
                info = dict(cached_trans.get("info") or {})

                self._cached_step += 1
                if self._cached_step >= len(self._cached_transitions):
                    done = True

                terminated = done
                truncated = False
                info["action_mask"] = self.get_action_mask()
                if self.current_state is not None:
                    self.current_state.total_reward += reward
                return next_obs, reward, terminated, truncated, info
            else:
                # Action DOESN'T match cached action (RL is exploring a different path)
                # Fall back to simulated step but scale reward using statistics from cached data (mean reward from cache)
                obs, reward, terminated, truncated, info = self._execute_step(action, simulated=True)

                scale_factor = (self.cached_mean_reward / self.sim_baseline_mean_reward) if self.sim_baseline_mean_reward > 0 else 1.0
                unscaled_reward = reward
                reward = reward * scale_factor
                if self.current_state is not None:
                    self.current_state.total_reward = self.current_state.total_reward - unscaled_reward + reward

                self._cached_step += 1
                if self._cached_step >= len(self._cached_transitions):
                    terminated = True

                info["action_mask"] = self.get_action_mask()
                info["scaled_by_cached_mean"] = True
                info["cached_mean_reward"] = self.cached_mean_reward
                return obs, reward, terminated, truncated, info

        # Standard execution (Simulated or Live LLM)
        return self._execute_step(action, simulated=self.simulated)

    def render(self):
        if self.current_state:
            print(f"[State Step: {self.current_state.step_count}] History: {self.current_state.action_history}")
