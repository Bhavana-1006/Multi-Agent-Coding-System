import re
from Agents.base_agent import BaseAgent
from execution.rangoli_generator import (
    build_rangoli_script,
    is_rangoli_requirement,
    parse_rangoli_constraints,
)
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

    def _generate_single_candidate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 4096) -> str:
        response = generate(
            prompt=prompt,
            system_prompt="You are a Senior Principal Software Engineer writing robust, highly optimized, and bug-free code.",
            temperature=temperature,
            max_tokens=max_tokens,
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

        if is_rangoli_requirement(state.raw_requirement):
            rc = state.rangoli_design or parse_rangoli_constraints(state.raw_requirement)
            state.rangoli_design = rc
            has_blueprints = bool(
                state.retrieved_context
                and "Retrieved Rangoli Reference Blueprints" in state.retrieved_context
            )

            has_explicit_dot_grid = bool(rc.get("grid_explicit"))
            has_custom_constraints = bool(
                re.search(
                    r"\b(connection|connections|adjacent|less than|at most|maximum|max|only one|single|flowers?|petals?|colors?|colours?|without|should|must|contain|include|degree|edge|edges|no\s+cross|non[\s-]crossing)\b",
                    state.raw_requirement,
                    re.IGNORECASE,
                )
            )
            # For rich dynamic motifs (peacock, butterfly, heart, diwali, lotus, distinct multicolor petals,
            # spiral/mandala, etc.), use the dynamic procedural engine directly so we guarantee crisp,
            # accurate, complete visual geometry even without external LLM latency or truncation.
            use_llm_first = (
                not rc.get("uses_dynamic_engine")
                and (has_blueprints or has_custom_constraints or not has_explicit_dot_grid)
            )
            if use_llm_first:
                blueprint_guidance = (
                    "inspired by the retrieved reference blueprints and user request."
                    if has_blueprints
                    else "faithfully matching the exact subject, motifs, and style described in the user request (do NOT fall back to a generic dot grid unless asked)."
                )
                rangoli_prompt = f"""Write a complete, self-contained Python Matplotlib script to draw a rich, symmetrical Indian Rangoli/Kolam/Muggu {blueprint_guidance}

{full_context}

Explicit Parsed Constraints:
- Category: {rc['category']}
- Primary Motif: {rc.get('primary_motif')}
- Shape: {rc.get('shape')}
- Layers: {rc.get('layers')}
- Grid Dimensions: {f"{rc['rows']}x{rc['cols']}" if has_explicit_dot_grid else 'not specified (design freely for the requested motif)'}
- Petal Count: {rc['petal_count'] if rc['petal_count'] is not None else 'choose harmoniously'}
- Distinct Color Per Petal: {bool(rc.get('distinct_petal_colors'))}
- Symmetry: {rc['symmetry_label'] or 'match the requested subject and style'}
- Layout: {rc['layout'] or 'match the requested subject and style'}
- Decorations: {', '.join(rc.get('decorations') or []) or 'traditional decorative borders'}
- Requested Colors: {', '.join(rc['colors']) if rc['colors'] else 'use a vibrant traditional palette suited to the prompt'}

STRICT REQUIREMENTS:
- Keep the script CONCISE (under 65 lines, no long docstrings or verbose comments) so it completes cleanly without truncation.
- Use `matplotlib.pyplot` (and `matplotlib.patches`) with `ax.set_aspect("equal")` and `ax.axis("off")`.
- Do NOT use `os`, `subprocess`, `sys`, `tkinter`, `pygame`, or `input()`.
- Do NOT merely print ASCII dots; faithfully draw the exact constraints and motifs requested by the user (and blueprint motifs if provided).
- Ensure the drawing function is called inside `if __name__ == "__main__":` and ends with `plt.show()`.
- Return ONLY executable Python code inside a ```python ... ``` block.
"""
                try:
                    for idx, temp in enumerate((0.2, 0.45)):
                        cand = self._generate_single_candidate(rangoli_prompt, temperature=temp, max_tokens=900)
                        if not cand or not cand.strip():
                            continue
                        uses_visual = any(
                            tok in cand for tok in ("matplotlib", "pylab", "turtle", "<svg")
                        )
                        has_render_call = any(
                            tok in cand for tok in ("plt.show(", "savefig(", "turtle.done(", "print(")
                        )
                        if not (uses_visual and has_render_call):
                            self.log(f"Rangoli LLM candidate #{idx + 1} missing visual renderer; retrying...")
                            continue
                        try:
                            compile(cand, "<string>", "exec")
                            import ast
                            parsed = ast.parse(cand)
                            defined_funcs = {
                                n.name for n in parsed.body if isinstance(n, ast.FunctionDef)
                            }
                            if defined_funcs:
                                has_top_level_call = any(
                                    isinstance(n, ast.Call)
                                    and isinstance(n.func, ast.Name)
                                    and n.func.id in defined_funcs
                                    for node in parsed.body
                                    if not isinstance(node, ast.FunctionDef)
                                    for n in ast.walk(node)
                                )
                                if not has_top_level_call:
                                    self.log(f"Rangoli LLM candidate #{idx + 1} never calls its drawing function; retrying...")
                                    continue
                            state.code = cand
                            state.action_history.append(self.name)
                            state.step_count += 1
                            self.log(
                                f"Synthesized blueprint-guided {rc['category']} Rangoli script "
                                f"({len(cand.splitlines())} lines)."
                            )
                            return state
                        except SyntaxError:
                            self.log(f"Rangoli LLM candidate #{idx + 1} failed syntax check; retrying...")
                            continue
                except Exception as exc:
                    self.log(f"Rangoli LLM synthesis unavailable ({exc}); using dynamic procedural generator.")

            # Dynamic procedural Rangoli engine / category-specific fallback generator
            rangoli_code = build_rangoli_script(
                rows=rc["rows"],
                cols=rc["cols"],
                category=rc["category"],
                variant=rc["variant"],
                petal_count=rc["petal_count"],
                symmetry_folds=rc["symmetry_folds"],
                layout=rc["layout"],
                colors=rc["colors"],
                design_spec=rc,
            )
            state.code = rangoli_code
            state.action_history.append(self.name)
            state.step_count += 1
            if rc.get("is_chukkala_muggu"):
                self.log(
                    f"[MUGGU DEBUG] prompt={state.raw_requirement!r} | "
                    f"arrangement={rc.get('dot_arrangement')} | "
                    f"grid={rc['rows']}x{rc['cols']} | "
                    f"row_counts={rc.get('dot_row_counts')} | "
                    f"strategy={rc.get('muggu_pattern')} ({rc.get('line_style')}) | "
                    f"continuous_loop={rc.get('continuous_loop')}"
                )
            self.log(
                f"Synthesized {rc.get('muggu_pattern') or rc.get('primary_motif') or rc['category']} Matplotlib rangoli script "
                f"({rc['rows']}x{rc['cols']}, {len(rangoli_code.splitlines())} lines)."
            )
            return state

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
