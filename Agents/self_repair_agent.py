import re
from Agents.base_agent import BaseAgent
from execution.visual_sandbox import is_visual_or_standalone_requirement
from schemas.state import ProjectState
from llm.client import generate

class SelfRepairAgent(BaseAgent):
    def __init__(self, n_candidates: int = 3):
        super().__init__(
            name="SelfRepairAgent",
            description="Fixes bugs and refines code based on test feedback and root-cause analysis."
        )
        self.n_candidates = n_candidates

    @staticmethod
    def _extract_code(response: str) -> str:
        match = re.search(r"```(?:python)?\s*(.*?)\s*```", response, re.DOTALL)
        if match:
            return match.group(1).strip()
        clean = re.sub(r"^```(?:python)?\s*", "", response.strip(), flags=re.MULTILINE)
        clean = re.sub(r"```$", "", clean.strip(), flags=re.MULTILINE).strip()
        return clean

    def run(self, state: ProjectState) -> ProjectState:
        self.log("Applying self-repair to fix detected defects...")

        if not state.code or not state.code.strip():
            state.action_history.append(self.name)
            state.step_count += 1
            return state

        current_pass_ratio = 0.0
        if state.test_result is not None and state.test_result.total_tests > 0:
            current_pass_ratio = float(state.test_result.passed_tests) / float(state.test_result.total_tests)
        elif state.test_result is not None and state.test_result.passed:
            current_pass_ratio = 1.0

        # Anchor repair on best_code if a previous repair regressed test pass ratio
        base_code = state.code
        if state.best_code and state.best_pass_ratio > current_pass_ratio:
            base_code = state.best_code
            self.log(
                f"Restoring best_code (pass_ratio={state.best_pass_ratio:.2f} > current={current_pass_ratio:.2f}) as repair base."
            )
        elif state.best_code is None:
            state.best_code = state.code

        repair_context = []
        if state.error_analysis:
            repair_context.append(f"Root Cause Diagnostics:\n{state.error_analysis}")

        if state.test_result and not state.test_result.passed:
            repair_context.append(f"Test Stderr:\n{state.test_result.stderr}")

        if state.review_feedback and not state.review_feedback.passed_review:
            repair_context.append(f"Review Issues:\n{state.review_feedback.issues}")

        if state.repair_history:
            recent_history = "\n".join(f"- {entry}" for entry in state.repair_history[-5:])
            repair_context.append(f"Prior Failed Repair Attempts (avoid repeating):\n{recent_history}")

        full_diag = "\n\n".join(repair_context) if repair_context else "Refactor and optimize the implementation."

        extra_rule = ""
        if is_visual_or_standalone_requirement(state.raw_requirement):
            extra_rule = (
                "\n- For visual/standalone programs, keep the fix concise (under 45 lines), do NOT import `os` or `subprocess`, "
                "ensure the script executes its entry point (e.g. `if __name__ == '__main__':`), and print `<svg>...</svg>` with `print(svg)` (or call `turtle.done()` / `plt.show()`)."
            )

        prompt = f"""You are a Python Self-Repair Agent. Fix all bugs and modify the code so it satisfies all requirements and passes all tests:

Requirements:
{state.raw_requirement}

Current Buggy Code:
```python
{base_code}
```

Diagnostics & Feedback:
{full_diag}

INSTRUCTIONS:
- Return ONLY the updated, fully repaired Python code.
- Do NOT include markdown commentary or conversation.
- Ensure the fix handles all edge cases.{extra_rule}
"""
        temperatures = [0.1, 0.3, 0.5][:max(1, self.n_candidates)]
        accepted_code = None

        for idx, temp in enumerate(temperatures):
            response = generate(
                prompt=prompt,
                system_prompt="You are an Autonomous Self-Repair Coding Specialist.",
                temperature=temp,
            )
            clean_code = self._extract_code(response)
            if not clean_code:
                continue

            try:
                compile(clean_code, "<string>", "exec")
                accepted_code = clean_code
                break
            except SyntaxError as exc:
                state.repair_history.append(
                    f"Attempt {state.repair_attempt_count + 1} candidate #{idx + 1}: "
                    f"SyntaxError: {exc.msg} (line {exc.lineno})"
                )
                self.log(f"Repair candidate #{idx + 1} failed syntax check ({exc.msg}); retrying...")

        if accepted_code is not None:
            state.code = accepted_code
            # Reset test_result since code has been modified and must be re-tested
            state.test_result = None
            self.log(f"Self-repair patch generated ({len(accepted_code.splitlines())} lines). Ready for testing.")
        else:
            state.code = state.best_code or base_code
            self.log("All repair candidates failed syntax validation; preserved previous best code.")

        state.repair_attempt_count += 1
        state.action_history.append(self.name)
        state.step_count += 1
        return state
