import ast
import re
from Agents.base_agent import BaseAgent
from schemas.state import ProjectState, TestExecutionResult, TestCaseDetail
from execution.pytest_runner import run_tests_in_sandbox, run_script_in_sandbox
from execution.rangoli_generator import is_rangoli_requirement, parse_rangoli_constraints
from execution.visual_sandbox import is_visual_or_standalone_requirement, is_standalone_script
from execution.visual_validator import validate_rangoli_image
from llm.client import generate

def extract_python_code(text: str) -> str:
    if not text: return ""
    match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    if match: return match.group(1).strip()
    clean = re.sub(r"^```(?:python)?\s*", "", text.strip(), flags=re.MULTILINE)
    clean = re.sub(r"```$", "", clean.strip(), flags=re.MULTILINE).strip()
    return clean

def extract_interface_signatures(code: str) -> list[str]:
    """Extracts top-level function and class signatures without implementation bodies."""
    if not code:
        return []
    signatures = []
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                signatures.append(f"def {node.name}({', '.join(args)}): ...")
            elif isinstance(node, ast.ClassDef):
                signatures.append(f"class {node.name}: ...")
    except Exception:
        matches = re.findall(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*\s*\(.*?\)):", code)
        signatures = [f"def {m}: ..." for m in matches]
    return signatures

class TestingAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="TestingAgent",
            description="Generates unit tests (if not already present) and executes tests in the sandbox."
        )

    def run(self, state: ProjectState) -> ProjectState:
        self.log("Running automated testing suite in sandbox...")
        
        if not state.code or not state.code.strip():
            state.test_result = TestExecutionResult(
                passed=False,
                total_tests=0,
                passed_tests=0,
                failed_tests=0,
                stdout="",
                stderr="No code available to test.",
                error_type="MissingCode"
            )
            state.action_history.append(self.name)
            state.step_count += 1
            return state
            
        # Standalone / visual script verification when no explicit unit tests are given
        if (not state.test_code or not state.test_code.strip()) and (
            is_visual_or_standalone_requirement(state.raw_requirement) or is_standalone_script(state.code)
        ):
            self.log("Executing standalone/visual script in sandbox...")
            is_rangoli = is_rangoli_requirement(state.raw_requirement)
            sandbox_timeout = 20.0 if is_rangoli or "matplotlib" in state.code else 5.0
            script_res = run_script_in_sandbox(
                code=state.code,
                timeout=sandbox_timeout,
                save_png=is_rangoli,
                png_prefix="rangoli",
            )
            svg_output = script_res.get("svg")
            png_path = script_res.get("png_path")
            state.visual_svg = svg_output or None
            state.visual_png_path = png_path or None
            has_output = bool(svg_output or png_path or script_res.get("stdout"))

            if script_res.get("success") and is_rangoli:
                if not svg_output and not png_path:
                    result = TestExecutionResult(
                        passed=False,
                        total_tests=1,
                        passed_tests=0,
                        failed_tests=1,
                        test_details=[
                            TestCaseDetail(
                                name="Rangoli Visual Rendering",
                                assertion="visual_image_rendered",
                                passed=False,
                                error=(
                                    "MissingVisualOutput: Rangoli requests must render a graphical, symmetrical "
                                    "rangoli image (via Matplotlib/Turtle/SVG/PNG), not merely print dots to the terminal."
                                ),
                            )
                        ],
                        stdout=script_res.get("stdout", ""),
                        stderr=(
                            "Script executed without errors but produced no rendered visual PNG/SVG output. "
                            "A rangoli request must never be treated as a dot-printing exercise; render the "
                            "decorative rangoli using Matplotlib (ending with plt.show()) or Turtle (ending with turtle.done())."
                        ),
                        error_type="MissingVisualOutput",
                    )
                elif png_path:
                    design_spec = state.rangoli_design or parse_rangoli_constraints(state.raw_requirement)
                    state.rangoli_design = design_spec
                    val_report = validate_rangoli_image(
                        png_path=png_path,
                        design_spec=design_spec,
                        code=state.code,
                    )
                    # Extract generation-level Chukkala Muggu geometry telemetry if present
                    muggu_meta = None
                    raw_out = script_res.get("stdout", "") or ""
                    for line in raw_out.splitlines():
                        if line.startswith("__MUGGU_META__:"):
                            try:
                                import json as _json
                                muggu_meta = _json.loads(line.split("__MUGGU_META__:", 1)[1].strip())
                            except Exception:
                                muggu_meta = None
                            break
                    if muggu_meta:
                        val_report["muggu_geometry"] = muggu_meta
                        has_paths = int(muggu_meta.get("path_count", 0)) > 0 and int(muggu_meta.get("unique_coord_count", 0)) >= 2
                        val_report.setdefault("checks", {})["paths_connected_to_dots"] = has_paths
                        if not has_paths:
                            val_report["valid"] = False
                            val_report["error_type"] = "MissingMugguPaths"
                            val_report.setdefault("issues", []).append("Dot grid contains no meaningful connecting paths beyond the dots.")
                        self.log(
                            f"[MUGGU DEBUG] prompt={state.raw_requirement!r} | "
                            f"arrangement={muggu_meta.get('dot_arrangement')} | "
                            f"rows={muggu_meta.get('dot_row_counts')} | "
                            f"strategy={muggu_meta.get('muggu_pattern')} ({muggu_meta.get('line_style')}) | "
                            f"paths={muggu_meta.get('path_count')} | "
                            f"unique_coords={muggu_meta.get('unique_coord_count')} | "
                            f"geom_sig={muggu_meta.get('geometry_signature')} | "
                            f"png={png_path}"
                        )
                    state.visual_validation = val_report
                    if val_report.get("valid"):
                        details = [
                            TestCaseDetail(
                                name=f"Visual Check: {k}",
                                assertion=k,
                                passed=bool(v),
                            )
                            for k, v in val_report.get("checks", {}).items()
                        ]
                        result = TestExecutionResult(
                            passed=True,
                            total_tests=max(1, len(details)),
                            passed_tests=max(1, len(details)),
                            failed_tests=0,
                            test_details=details or [
                                TestCaseDetail(
                                    name="Rangoli Visual Validation",
                                    assertion="validate_rangoli_image()",
                                    passed=True,
                                )
                            ],
                            stdout=(script_res.get("stdout", "") + "\n" + val_report.get("summary", "")).strip(),
                            stderr=script_res.get("stderr", ""),
                            error_type=None,
                        )
                    else:
                        checks = val_report.get("checks", {})
                        details = [
                            TestCaseDetail(
                                name=f"Visual Check: {k}",
                                assertion=k,
                                passed=bool(v),
                                error=None if v else "; ".join(val_report.get("issues", [])),
                            )
                            for k, v in checks.items()
                        ]
                        passed_cnt = sum(1 for v in checks.values() if v)
                        total_cnt = max(1, len(checks))
                        result = TestExecutionResult(
                            passed=False,
                            total_tests=total_cnt,
                            passed_tests=passed_cnt,
                            failed_tests=total_cnt - passed_cnt,
                            test_details=details or [
                                TestCaseDetail(
                                    name="Rangoli Visual Validation",
                                    assertion="validate_rangoli_image()",
                                    passed=False,
                                    error=val_report.get("summary", "Image validation failed"),
                                )
                            ],
                            stdout=script_res.get("stdout", ""),
                            stderr=val_report.get("summary", "Rangoli PNG validation failed."),
                            error_type=val_report.get("error_type") or "BlankImageError",
                        )
                else:
                    # SVG-only fallback (e.g. turtle script without PNG)
                    result = TestExecutionResult(
                        passed=True,
                        total_tests=1,
                        passed_tests=1,
                        failed_tests=0,
                        test_details=[
                            TestCaseDetail(
                                name="Rangoli Visual Rendering",
                                assertion="run_script_in_sandbox()",
                                passed=True,
                            )
                        ],
                        stdout=script_res.get("stdout", ""),
                        stderr=script_res.get("stderr", ""),
                        error_type=None,
                    )
            elif script_res.get("success") and has_output:
                result = TestExecutionResult(
                    passed=True,
                    total_tests=1,
                    passed_tests=1,
                    failed_tests=0,
                    test_details=[
                        TestCaseDetail(
                            name="Rangoli Visual Rendering" if is_rangoli else "Standalone Script Execution",
                            assertion="run_script_in_sandbox()",
                            passed=True,
                        )
                    ],
                    stdout=script_res.get("stdout", ""),
                    stderr=script_res.get("stderr", ""),
                    error_type=None,
                )
            elif script_res.get("success") and not has_output:
                result = TestExecutionResult(
                    passed=False,
                    total_tests=1,
                    passed_tests=0,
                    failed_tests=1,
                    test_details=[
                        TestCaseDetail(
                            name="Standalone Script Execution",
                            assertion="output_produced",
                            passed=False,
                            error="EmptyOutputError: Script produced no stdout or SVG output.",
                        )
                    ],
                    stdout="",
                    stderr="Script executed without errors but produced no stdout or visual SVG output. Ensure the main drawing/printing function is called when the script runs.",
                    error_type="EmptyOutputError",
                )
            else:
                err_str = script_res.get("error") or "ExecutionError"
                result = TestExecutionResult(
                    passed=False,
                    total_tests=1,
                    passed_tests=0,
                    failed_tests=1,
                    test_details=[
                        TestCaseDetail(
                            name="Standalone Script Execution",
                            assertion="run_script_in_sandbox()",
                            passed=False,
                            error=err_str,
                        )
                    ],
                    stdout=script_res.get("stdout", ""),
                    stderr=script_res.get("stderr", ""),
                    error_type=err_str.split(":")[0].strip() if ":" in err_str else err_str,
                )
        else:
            # If test_code has not been defined yet, generate unit tests (Contract-First)
            if not state.test_code or not state.test_code.strip():
                self.log("Generating contract-first unit test cases from specifications...")
                
                context_parts = [f"Problem Requirement:\n{state.raw_requirement}"]
                
                if state.structured_requirement:
                    spec = state.structured_requirement
                    context_parts.append(
                        f"Specification Contract:\n"
                        f"- Summary: {spec.summary}\n"
                        f"- Expected Inputs: {', '.join(spec.inputs) if spec.inputs else 'N/A'}\n"
                        f"- Expected Outputs: {', '.join(spec.outputs) if spec.outputs else 'N/A'}\n"
                        f"- Constraints: {', '.join(spec.constraints) if spec.constraints else 'N/A'}\n"
                        f"- Critical Edge Cases: {', '.join(spec.edge_cases) if spec.edge_cases else 'N/A'}"
                    )
                    
                signatures = extract_interface_signatures(state.code)
                if signatures:
                    context_parts.append("Target Callable Signatures to test:\n" + "\n".join(signatures))
                    
                full_context = "\n\n".join(context_parts)
                
                prompt = f"""You are a Lead QA Engineer writing exhaustive, black-box unit tests based STRICTLY on requirements and contracts.

{full_context}

REQUIREMENTS FOR TEST SUITE:
1. Ground Truth Verification: Calculate expected results mathematically and logically from the requirements. Do NOT guess.
2. Coverage: Include 5-8 diverse test cases:
   - Standard typical use cases.
   - Boundary conditions and extreme limits.
   - All critical edge cases listed above (e.g. empty inputs, negative values, single elements, type edge cases).
3. Format: Return ONLY executable Python assertions inside a ```python ... ``` block.
   Example:
   assert target_function(arg1, arg2) == expected_result
   assert target_function(edge_case_input) == expected_edge_result
4. Do NOT import unittest or write dummy assertions like `assert True`. Write concrete, validating assertions.
"""
                test_response = generate(
                    prompt=prompt,
                    system_prompt="You are a Principal Software Quality Assurance Engineer specializing in contract-first black-box testing.",
                    temperature=0.2,
                    max_tokens=2048
                )
                
                clean_tests = extract_python_code(test_response)
                state.test_code = clean_tests
                
            # Execute tests in sandbox
            result = run_tests_in_sandbox(code=state.code, test_code=state.test_code, timeout=5.0)
        state.test_result = result

        pass_ratio = (
            float(result.passed_tests) / float(result.total_tests)
            if result.total_tests > 0
            else (1.0 if result.passed else 0.0)
        )
        if state.best_code is None or pass_ratio > state.best_pass_ratio:
            state.best_code = state.code
            state.best_pass_ratio = pass_ratio

        if not result.passed and state.action_history and state.action_history[-1] == "SelfRepairAgent":
            stderr_preview = (result.stderr or "").strip().splitlines()
            short_err = stderr_preview[-1] if stderr_preview else (result.error_type or "TestFailure")
            state.repair_history.append(
                f"Attempt {state.repair_attempt_count}: {result.passed_tests}/{result.total_tests} passed "
                f"({result.error_type}): {short_err[:200]}"
            )

        state.action_history.append(self.name)
        state.step_count += 1
        
        if result.passed:
            self.log(f"All {result.total_tests} tests PASSED! Verified.")
        else:
            self.log(f"Tests FAILED ({result.failed_tests}/{result.total_tests} failed). Error: {result.error_type}")
            
        return state
