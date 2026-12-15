import ast
import re
from typing import Any, Dict, List, Optional

from Agents.base_agent import BaseAgent
from execution.rangoli_generator import (
    is_rangoli_requirement,
    parse_rangoli_constraints,
)
from llm.client import generate_json
from schemas.state import ProjectState, RequirementSpec

_CONSTRAINT_PATTERN = re.compile(
    r"(?:O\([^)]+\)|<=|>=|<|>|\bmust\b|\bconstraint|\bcomplexity\b|\bguarantee|\bsorted\b|\bnon-negative\b|\bpositive\b)",
    re.IGNORECASE,
)
_EDGE_CASE_PATTERN = re.compile(
    r"(?:\bempty\b|\bzero\b|\bnegative\b|\bsingle\b|\bduplicate\b|\bnull\b|\bnone\b|\bedge case|\bboundary\b)",
    re.IGNORECASE,
)
_DOCTEST_PATTERN = re.compile(r">>>\s*(.+)")
_DEF_SIG_PATTERN = re.compile(
    r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([^\n:]+))?\s*:",
    re.MULTILINE,
)


def _extract_python_candidate(raw_text: str) -> str:
    """Extract Python code from markdown fences if present, otherwise return raw text."""
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    return raw_text


def _parse_ast_with_stub_body(code: str) -> Optional[ast.Module]:
    """Parse Python code, appending `pass` if it ends at a stubbed function docstring."""
    try:
        return ast.parse(code)
    except SyntaxError:
        try:
            return ast.parse(code.rstrip() + "\n    pass\n")
        except SyntaxError:
            return None


def _extract_docstring_details(docstring: str) -> Dict[str, Any]:
    """Deterministically extract summary, constraints, and edge cases from a docstring."""
    lines = [line.strip() for line in docstring.splitlines()]
    non_empty = [line for line in lines if line and not line.startswith(">>>")]

    # First sentence/line before doctests or blank lines as summary
    summary_lines: List[str] = []
    for line in lines:
        if not line:
            if summary_lines:
                break
            continue
        if line.startswith(">>>") or line.lower().startswith(("example", "for example", "note:", "args:", "returns:")):
            break
        summary_lines.append(line)
    summary = " ".join(summary_lines).strip() or (non_empty[0] if non_empty else "")

    constraints: List[str] = []
    for line in non_empty:
        if _CONSTRAINT_PATTERN.search(line) and line not in constraints:
            constraints.append(line)

    edge_cases: List[str] = []
    for match in _DOCTEST_PATTERN.finditer(docstring):
        example = match.group(1).strip()
        if example and example not in edge_cases:
            edge_cases.append(f"Doctest: {example}")

    for line in non_empty:
        if _EDGE_CASE_PATTERN.search(line) and line not in edge_cases:
            edge_cases.append(line)

    return {
        "summary": summary,
        "constraints": constraints,
        "edge_cases": edge_cases,
    }


def parse_structured_requirement(raw_requirement: str) -> Optional[RequirementSpec]:
    """
    Deterministically parse structured prompts (e.g., HumanEval function signatures
    and docstrings) into a validated RequirementSpec using AST and regex.
    Returns None if the prompt has no structured function signature.
    """
    if not raw_requirement or not raw_requirement.strip():
        return None

    candidate = _extract_python_candidate(raw_requirement)
    tree = _parse_ast_with_stub_body(candidate)

    func_nodes: List[Any] = []
    if tree is not None:
        func_nodes = [
            n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]

    if func_nodes:
        # Prefer the primary top-level / last defined function (HumanEval helper + target)
        top_funcs = [
            n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        target_fn = top_funcs[-1] if top_funcs else func_nodes[-1]

        inputs: List[str] = []
        all_args = (
            list(target_fn.args.posonlyargs)
            + list(target_fn.args.args)
            + list(target_fn.args.kwonlyargs)
        )
        for arg in all_args:
            ann = ast.unparse(arg.annotation) if arg.annotation is not None else "Any"
            inputs.append(f"{arg.arg}: {ann}")
        if target_fn.args.vararg:
            ann = ast.unparse(target_fn.args.vararg.annotation) if target_fn.args.vararg.annotation else "Any"
            inputs.append(f"*{target_fn.args.vararg.arg}: {ann}")
        if target_fn.args.kwarg:
            ann = ast.unparse(target_fn.args.kwarg.annotation) if target_fn.args.kwarg.annotation else "Any"
            inputs.append(f"**{target_fn.args.kwarg.arg}: {ann}")

        ret_ann = ast.unparse(target_fn.returns) if target_fn.returns is not None else "Any"
        outputs = [f"return: {ret_ann}"]

        docstring = ast.get_docstring(target_fn) or ""
        details = _extract_docstring_details(docstring)
        summary = details["summary"] or f"Implement `{target_fn.name}`."

        return RequirementSpec.model_validate(
            {
                "summary": summary,
                "inputs": inputs,
                "outputs": outputs,
                "constraints": details["constraints"],
                "edge_cases": details["edge_cases"],
                "target_language": "python",
            }
        )

    # Regex fallback for partial/unparsable Python signatures
    sig_match = _DEF_SIG_PATTERN.search(candidate)
    if sig_match:
        fn_name = sig_match.group(1)
        raw_params = sig_match.group(2).strip()
        ret_type = (sig_match.group(3) or "Any").strip()
        inputs = [p.strip() for p in raw_params.split(",") if p.strip()] if raw_params else []

        doc_match = re.search(r'(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', candidate[sig_match.end():], re.DOTALL)
        docstring = doc_match.group(1) if doc_match else ""
        details = _extract_docstring_details(docstring)
        summary = details["summary"] or f"Implement `{fn_name}`."

        return RequirementSpec.model_validate(
            {
                "summary": summary,
                "inputs": inputs,
                "outputs": [f"return: {ret_type}"],
                "constraints": details["constraints"],
                "edge_cases": details["edge_cases"],
                "target_language": "python",
            }
        )

    return None


class RequirementAnalyzerAgent(BaseAgent):
    """
    RequirementAnalyzer deterministically parses structured prompts (e.g., HumanEval
    signatures and docstrings) into a validated RequirementSpec JSON schema, falling
    back to validated LLM JSON extraction only for unstructured natural-language prompts.
    """

    def __init__(self):
        super().__init__(
            name="RequirementAnalyzer",
            description="Analyzes, structures, and extracts inputs, outputs, constraints, and edge cases."
        )

    def run(self, state: ProjectState) -> ProjectState:
        self.log("Analyzing and structuring user requirement...")

        spec = parse_structured_requirement(state.raw_requirement)
        if spec is not None:
            self.log("Deterministically parsed structured requirement via AST/regex.")
        elif is_rangoli_requirement(state.raw_requirement):
            rc = parse_rangoli_constraints(state.raw_requirement)
            state.rangoli_design = rc
            rows, cols = rc["rows"], rc["cols"]
            category = rc["category"] or "dot_based_muggu"
            motif = rc.get("primary_motif") or category
            category_labels = {
                "dot_based_muggu": f"dot-based Indian Muggu (pulli kolam) around an exact {rows}x{cols} dot grid",
                "floral_rangoli": f"radial multi-ring floral Rangoli featuring {motif} motifs",
                "sikku_kambi_kolam": f"continuous interlaced Sikku/Kambi Kolam weaving rounded loops around a {rows}x{cols} pulli lattice",
                "geometric_symmetrical": "precision sacred-geometry symmetrical Rangoli with nested polygons and star facets",
            }
            inputs = [
                f"category: str = '{category}'",
                f"primary_motif: str = '{motif}'",
                f"shape: str = '{rc.get('shape', 'circle')}'",
                f"layers: int = {rc.get('layers', 3)}",
                f"rows: int = {rows}",
                f"cols: int = {cols}",
            ]
            if rc.get("is_chukkala_muggu"):
                inputs.extend([
                    f"dot_arrangement: str = '{rc.get('dot_arrangement')}'",
                    f"dot_row_counts: list[int] = {rc.get('dot_row_counts')}",
                    f"muggu_pattern: str = '{rc.get('muggu_pattern')}'",
                    f"line_style: str = '{rc.get('line_style')}'",
                    f"continuous_loop: bool = {bool(rc.get('continuous_loop'))}",
                ])
            if rc["petal_count"] is not None:
                inputs.append(f"petal_count: int = {rc['petal_count']}")
            if rc.get("distinct_petal_colors"):
                inputs.append("distinct_petal_colors: bool = True")
            if rc["symmetry_label"]:
                inputs.append(f"symmetry: str = '{rc['symmetry_label']}'")
            if rc["layout"]:
                inputs.append(f"layout: str = '{rc['layout']}'")
            if rc["colors"]:
                inputs.append(f"colors: list[str] = {rc['colors']}")
            if rc.get("decorations"):
                inputs.append(f"decorations: list[str] = {rc['decorations']}")

            constraints = [
                f"Match requested Rangoli motif '{motif}' (category: {category}, shape: {rc.get('shape', 'circle')}).",
                "Ensure clean symmetry and vibrant colors honoring any user-specified palette, petal count, or distinct multicolor request.",
                "Render actual visual graphics with Matplotlib/NumPy/Turtle and save as PNG; do NOT merely print dots in the terminal.",
            ]
            if rc.get("is_chukkala_muggu"):
                constraints.insert(
                    0,
                    f"Use authentic Chukkala Muggu dot arrangement '{rc.get('dot_arrangement')}' "
                    f"with exact row counts {rc.get('dot_row_counts')} and pattern '{rc.get('muggu_pattern')}'.",
                )
            if category == "dot_based_muggu":
                constraints.insert(0, f"Use the exact {rows} rows x {cols} columns dot grid as reference points.")
            elif category == "sikku_kambi_kolam":
                constraints.insert(0, "Weave smooth rounded loops and crossovers around the pulli dot lattice.")
            if rc.get("distinct_petal_colors"):
                constraints.append("Each petal must have a distinctly different visible color.")

            self.log(f"Detected rangoli request: motif={motif}, category={category}, grid={rows}x{cols}.")
            spec = RequirementSpec(
                summary=(
                    f"Render a symmetrical, colorful {category_labels[category]} ({rc.get('display_title', motif)}) using Matplotlib."
                ),
                inputs=inputs,
                outputs=[
                    "visual_png: Rendered high-resolution PNG Rangoli image",
                    "visual_svg: Rendered vector SVG Rangoli preview",
                ],
                constraints=constraints,
                edge_cases=[
                    "Rectangular (rows != cols) as well as square dot grids must remain symmetrically centered.",
                    "Avoid desktop GUI windows or blocked system imports; end with plt.show() or turtle.done().",
                    "Image must not be blank and must satisfy visual validation checks.",
                ],
                target_language="python",
            )
        else:
            prompt = f"""Analyze the following software requirement and extract structured technical specifications:
Requirement:
\"\"\"
{state.raw_requirement}
\"\"\"

Extract:
1. summary: A 1-2 sentence technical summary
2. inputs: List of expected input arguments, types, and descriptions
3. outputs: List of expected return types and values
4. constraints: List of algorithmic/complexity or environment constraints
5. edge_cases: List of critical boundary conditions (e.g. empty lists, negative numbers, large inputs)
6. target_language: Target programming language (e.g., 'python')
"""
            spec = generate_json(
                prompt=prompt,
                schema_class=RequirementSpec,
                system_prompt="You are an expert Software Architect and Requirements Engineer."
            )

        state.structured_requirement = spec
        state.action_history.append(self.name)
        state.step_count += 1
        self.log(
            f"Extracted {len(spec.inputs)} inputs, {len(spec.constraints)} constraints, "
            f"and {len(spec.edge_cases)} edge cases."
        )
        return state
