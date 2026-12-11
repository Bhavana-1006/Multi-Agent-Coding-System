import re
from Agents.base_agent import BaseAgent
from execution.visual_sandbox import is_visual_or_standalone_requirement
from schemas.state import ProjectState
from llm.client import generate

def extract_python_code(text: str) -> str:
    """Extracts Python code from markdown fences or returns clean text."""
    if not text:
        return ""
    # Find ```python ... ```
    match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Otherwise strip leading/trailing fences
    clean = re.sub(r"^```(?:python)?\s*", "", text.strip(), flags=re.MULTILINE)
    clean = re.sub(r"```$", "", clean.strip(), flags=re.MULTILINE).strip()
    return clean

class CodingAgent(BaseAgent):
    def __init__(self, n_candidates: int = 3):
        super().__init__(
            name="CodingAgent",
            description="Generates complete, bug-free source code based on requirements, plan, and retrieved context."
        )
        self.n_candidates = n_candidates

    def _generate_single_candidate(self, prompt: str, temperature: float = 0.2) -> str:
        response = generate(
            prompt=prompt,
            system_prompt="You are a Senior Principal Software Engineer writing robust, highly optimized, and bug-free code.",
            temperature=temperature,
            max_tokens=4096
        )
        return extract_python_code(response)

    def run(self, state: ProjectState) -> ProjectState:
        self.log(f"Synthesizing source code (Best-of-{self.n_candidates} sampling)...")
        
        context_parts = [f"Problem Requirement:\n{state.raw_requirement}"]
        
        if state.structured_requirement:
            spec = state.structured_requirement
            context_parts.append(
                f"Structured Spec:\n"
                f"- Inputs: {', '.join(spec.inputs) if spec.inputs else 'N/A'}\n"
                f"- Outputs: {', '.join(spec.outputs) if spec.outputs else 'N/A'}\n"
                f"- Constraints: {', '.join(spec.constraints) if spec.constraints else 'N/A'}\n"
                f"- Edge Cases: {', '.join(spec.edge_cases) if spec.edge_cases else 'N/A'}"
            )
            
        if state.plan:
            context_parts.append("Implementation Plan:\n" + "\n".join(state.plan))
            
        if state.retrieved_context:
            context_parts.append(f"Retrieved Patterns / Documentation:\n{state.retrieved_context}")
            
        full_context = "\n\n".join(context_parts)

        if is_visual_or_standalone_requirement(state.raw_requirement):
            prompt = f"""Write a complete, concise, standalone Python program to solve the following task:

{full_context}

IMPORTANT INSTRUCTIONS:
- Output Type:
  * If the task is visual, graphical, artistic, a chart/diagram, an animation, or a physical/system simulation: generate clean, well-proportioned, centered SVG markup (`<svg xmlns="http://www.w3.org/2000/svg" ...>...</svg>`, using `<animate>`/`<animateTransform>`/`<set>` for animations) and print it with `print(svg)` (OR use `turtle` ending with `turtle.done()`, OR `matplotlib` ending with `plt.show()`). Self-contained SVG printed to stdout is preferred.
  * If the task is text, math, or console output: compute the result and print it clearly with `print(...)`.
- Execution Entry Point: Ensure the program actually executes and produces output when run directly — do NOT only define a function without calling it. You MUST call `print(...)` (or `turtle.done()` / `plt.show()`) inside `if __name__ == "__main__":` or at the bottom. Never return `(svg, bool)` or `(None, False)` without printing output.
- Keep it concise: Write clean, direct code (under 45 lines, without lengthy docstrings or boilerplate) so it stays complete and executable.
- Safe Imports: Include only safe standard library imports (e.g. math, random, colorsys). Do NOT import `os`, `subprocess`, `sys`, `tkinter`, `pygame`, `PyQt`, or write files to disk.
- Format: Write ONLY executable Python code inside a ```python ... ``` block.
- Do NOT include interactive `input()`.
"""
        else:
            prompt = f"""Write complete, clean, production-quality Python code to solve the following problem:

{full_context}

IMPORTANT INSTRUCTIONS:
- Function Names: Maintain exact function and class names specified in the requirement.
- Imports: Include all necessary standard library imports (e.g. typing, collections, math, functools).
- Edge Cases: Explicitly guard against empty inputs, boundaries, and negative or out-of-bound conditions.
- Format: Write ONLY executable Python code inside a ```python ... ``` block.
- Do NOT include interactive `input()`, example runs, or `if __name__ == '__main__':` blocks.
"""
        temperatures = [0.1, 0.3, 0.4][:max(1, self.n_candidates)]
        best_code = ""

        for idx, temp in enumerate(temperatures):
            cand = self._generate_single_candidate(prompt, temperature=temp)
            if not cand or not cand.strip():
                continue
            if not best_code:
                best_code = cand

            try:
                compile(cand, "<string>", "exec")
                best_code = cand
                self.log(f"Candidate #{idx+1} passed syntax check. Selected.")
                break
            except SyntaxError:
                self.log(f"Candidate #{idx+1} failed syntax check; retrying...")
                continue

        if not best_code:
            best_code = self._generate_single_candidate(prompt, temperature=0.1)
                
        state.code = best_code
        state.action_history.append(self.name)
        state.step_count += 1
        self.log(f"Selected code implementation ({len(best_code.splitlines())} lines).")
        return state
