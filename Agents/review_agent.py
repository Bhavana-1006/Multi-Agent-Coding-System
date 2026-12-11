import ast
import builtins
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from Agents.base_agent import BaseAgent
from llm.client import generate_json
from schemas.state import ProjectState, ReviewResult

_BUILTIN_NAMES: Set[str] = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__package__"}
_COMPLEXITY_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.Assert,
    ast.IfExp,
    ast.comprehension,
)


@dataclass
class StaticAnalysisReport:
    """Deterministic AST and static linter metrics for Python code."""

    syntax_error: Optional[str] = None
    function_count: int = 0
    documented_count: int = 0
    docstring_coverage: float = 1.0
    max_complexity: int = 1
    avg_complexity: float = 1.0
    undefined_names: List[str] = field(default_factory=list)
    lint_issues: List[str] = field(default_factory=list)
    static_score: float = 1.0
    critical_error: bool = False

    def to_summary_text(self) -> str:
        """Format static metrics for inclusion in the LLM review prompt."""
        lines = [
            f"- Static Score: {self.static_score:.2f} / 1.00",
            f"- Functions/Classes: {self.function_count} (Docstring coverage: {self.docstring_coverage:.0%})",
            f"- Cyclomatic Complexity: max={self.max_complexity}, avg={self.avg_complexity:.1f}",
            f"- Undefined Names: {', '.join(self.undefined_names) if self.undefined_names else 'None'}",
        ]
        if self.lint_issues:
            lines.append("- Static/Lint Findings:")
            lines.extend(f"  * {issue}" for issue in self.lint_issues[:10])
        else:
            lines.append("- Static/Lint Findings: None")
        return "\n".join(lines)


def _compute_cyclomatic_complexity(node: ast.AST) -> int:
    """Compute McCabe-style cyclomatic complexity for a function/module AST node."""
    complexity = 1
    for child in ast.walk(node):
        if isinstance(child, _COMPLEXITY_NODES):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(0, len(child.values) - 1)
        elif hasattr(ast, "match_case") and isinstance(child, ast.match_case):
            complexity += 1
    return complexity


def _extract_target_names(target: ast.AST) -> Set[str]:
    """Extract all bound variable names from an assignment/loop/with target."""
    names: Set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
        elts = [target.value] if isinstance(target, ast.Starred) else target.elts
        for elt in elts:
            names.update(_extract_target_names(elt))
    return names


def _collect_scope_bindings(stmts: List[ast.AST]) -> Set[str]:
    """Collect names bound in the current lexical scope without descending into nested defs."""
    bound: Set[str] = set()
    stack: List[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
            continue

        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                bound.update(_extract_target_names(t))
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            bound.update(_extract_target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            bound.update(_extract_target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    bound.update(_extract_target_names(item.optional_vars))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            bound.add(node.target.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)

        for child in ast.iter_child_nodes(node):
            stack.append(child)
    return bound


class _UndefinedNameVisitor(ast.NodeVisitor):
    """Lightweight scope-aware AST visitor to detect undefined variable references."""

    def __init__(self, initial_scope: Set[str]):
        self.scopes: List[Set[str]] = [set(initial_scope)]
        self.undefined: List[str] = []
        self._seen: Set[str] = set()

    def _is_bound(self, name: str) -> bool:
        return any(name in scope for scope in reversed(self.scopes))

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self._is_bound(node.id):
            if node.id not in self._seen:
                self._seen.add(node.id)
                self.undefined.append(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: Any) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
            self.visit(default)

        local_scope = _collect_scope_bindings(node.body)
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            local_scope.add(arg.arg)
        if node.args.vararg:
            local_scope.add(node.args.vararg.arg)
        if node.args.kwarg:
            local_scope.add(node.args.kwarg.arg)

        self.scopes.append(local_scope)
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)

        class_scope = _collect_scope_bindings(node.body)
        self.scopes.append(class_scope)
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
            self.visit(default)
        lam_scope: Set[str] = set()
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            lam_scope.add(arg.arg)
        if node.args.vararg:
            lam_scope.add(node.args.vararg.arg)
        if node.args.kwarg:
            lam_scope.add(node.args.kwarg.arg)
        self.scopes.append(lam_scope)
        self.visit(node.body)
        self.scopes.pop()

    def _visit_comprehension(self, elt_nodes: List[ast.AST], generators: List[ast.comprehension]) -> None:
        comp_scope: Set[str] = set()
        self.scopes.append(comp_scope)
        for gen in generators:
            self.visit(gen.iter)
            comp_scope.update(_extract_target_names(gen.target))
            for cond in gen.ifs:
                self.visit(cond)
        for elt in elt_nodes:
            self.visit(elt)
        self.scopes.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension([node.elt], node.generators)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension([node.elt], node.generators)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension([node.elt], node.generators)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension([node.key, node.value], node.generators)


def _find_ruff_executable() -> Optional[str]:
    """Locate ruff binary on PATH or alongside the active Python executable."""
    which_ruff = shutil.which("ruff")
    if which_ruff:
        return which_ruff
    scripts_dir = Path(sys.executable).parent
    for candidate in ("ruff.exe", "ruff"):
        path = scripts_dir / candidate
        if path.exists():
            return str(path)
    return None


def _run_ruff_lint(code: str) -> List[str]:
    """Run ruff static linter via stdin if available; returns formatted issue strings."""
    ruff_bin = _find_ruff_executable()
    if not ruff_bin:
        return []
    try:
        proc = subprocess.run(
            [ruff_bin, "check", "--output-format", "json", "--stdin-filename", "solution.py", "-"],
            input=code,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if not proc.stdout.strip():
            return []
        findings = json.loads(proc.stdout)
        issues: List[str] = []
        for item in findings:
            code_id = item.get("code", "LINT")
            msg = item.get("message", "")
            loc = item.get("location", {}).get("row", "?")
            issues.append(f"[{code_id}] line {loc}: {msg}")
        return issues
    except Exception:
        return []


def analyze_code_statically(code: str) -> StaticAnalysisReport:
    """
    Perform deterministic AST parsing, complexity/docstring analysis, undefined-name
    detection, and optional ruff static linting to compute a static quality score.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        err_msg = f"SyntaxError at line {exc.lineno or '?'}: {exc.msg}"
        return StaticAnalysisReport(
            syntax_error=err_msg,
            lint_issues=[err_msg],
            static_score=0.0,
            critical_error=True,
        )

    def_nodes: List[ast.AST] = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    func_nodes = [n for n in def_nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    function_count = len(def_nodes)
    documented_count = sum(1 for n in def_nodes if ast.get_docstring(n))
    docstring_coverage = (documented_count / function_count) if function_count > 0 else 1.0

    complexities = [_compute_cyclomatic_complexity(n) for n in func_nodes] or [_compute_cyclomatic_complexity(tree)]
    max_complexity = max(complexities)
    avg_complexity = sum(complexities) / len(complexities)

    # Check undefined names
    module_scope = _BUILTIN_NAMES | _collect_scope_bindings(tree.body)
    visitor = _UndefinedNameVisitor(module_scope)
    visitor.visit(tree)
    undefined_names = visitor.undefined

    # Check common AST anti-patterns
    lint_issues: List[str] = []
    for name in undefined_names:
        lint_issues.append(f"Undefined name '{name}' referenced.")

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            lint_issues.append(f"Bare 'except:' at line {node.lineno}; catch specific exceptions.")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    lint_issues.append(
                        f"Mutable default argument in '{node.name}' at line {node.lineno}."
                    )

    if max_complexity > 10:
        lint_issues.append(f"High cyclomatic complexity ({max_complexity} > 10); consider decomposing.")

    if function_count > 0 and docstring_coverage < 1.0:
        lint_issues.append(
            f"Missing docstrings on {function_count - documented_count}/{function_count} definitions."
        )

    ruff_issues = _run_ruff_lint(code)
    for r_issue in ruff_issues:
        if r_issue not in lint_issues:
            lint_issues.append(r_issue)

    # Compute deterministic static score in [0.0, 1.0]
    score = 1.0
    critical_error = bool(undefined_names)

    if undefined_names:
        score -= min(0.50, 0.25 * len(undefined_names))
    if max_complexity > 10:
        score -= min(0.25, 0.03 * (max_complexity - 10))
    if function_count > 0:
        score -= 0.15 * (1.0 - docstring_coverage)
    if ruff_issues:
        score -= min(0.20, 0.03 * len(ruff_issues))

    smell_count = sum(1 for i in lint_issues if "Bare 'except:'" in i or "Mutable default" in i)
    if smell_count:
        score -= min(0.15, 0.05 * smell_count)

    static_score = round(max(0.0, min(1.0, score)), 4)

    return StaticAnalysisReport(
        function_count=function_count,
        documented_count=documented_count,
        docstring_coverage=docstring_coverage,
        max_complexity=max_complexity,
        avg_complexity=avg_complexity,
        undefined_names=undefined_names,
        lint_issues=lint_issues,
        static_score=static_score,
        critical_error=critical_error,
    )


class ReviewAgent(BaseAgent):
    """
    ReviewAgent evaluates generated Python code using deterministic AST parsing
    and static linting combined with LLM semantic review to compute quality_score (q in [0, 1]).
    """

    def __init__(self):
        super().__init__(
            name="ReviewAgent",
            description="Reviews generated code for syntax, style, complexity, documentation, and edge case coverage."
        )

    def run(self, state: ProjectState) -> ProjectState:
        self.log("Reviewing generated code via AST parsing, static linting, and LLM analysis...")

        if not state.code or not state.code.strip():
            state.review_feedback = ReviewResult(
                quality_score=0.0,
                passed_review=False,
                issues=["No code available to review."],
                suggestions=["Invoke CodingAgent first to generate code."]
            )
            state.action_history.append(self.name)
            state.step_count += 1
            return state

        static_report = analyze_code_statically(state.code)

        # Short-circuit on SyntaxError without wasting an LLM call
        if static_report.syntax_error:
            state.review_feedback = ReviewResult(
                quality_score=0.0,
                passed_review=False,
                issues=[static_report.syntax_error],
                suggestions=["Fix the Python syntax error before re-reviewing."]
            )
            state.action_history.append(self.name)
            state.step_count += 1
            self.log(f"Review failed fast on SyntaxError. Quality Score: 0.00")
            return state

        prompt = f"""Review the following Python code against the requirements and static analysis report:

Requirements:
{state.raw_requirement}

Static Analysis & AST Report:
{static_report.to_summary_text()}

Code to Review:
```python
{state.code}
```

Evaluate:
1. quality_score: A float from 0.0 to 1.0 (1.0 = flawless, efficient, handles all edge cases; <0.6 = has bugs or missing handling).
2. passed_review: True if score >= 0.8 and no critical bugs found, False otherwise.
3. issues: List of potential bugs, logic defects, or unhandled edge cases.
4. suggestions: List of concrete code improvement suggestions.
"""
        review = generate_json(
            prompt=prompt,
            schema_class=ReviewResult,
            system_prompt="You are a strict Senior Staff Code Reviewer and QA Engineer."
        )

        # Normalize LLM score to [0.0, 1.0]
        llm_score = float(review.quality_score)
        if llm_score > 1.0:
            if llm_score <= 10.0:
                llm_score = llm_score / 10.0
            elif llm_score <= 100.0:
                llm_score = llm_score / 100.0
        llm_score = max(0.0, min(1.0, llm_score))

        # Anchor final quality_score with deterministic AST/static score
        blended_score = 0.4 * static_report.static_score + 0.6 * llm_score
        if static_report.critical_error:
            blended_score = min(blended_score, 0.5)
        review.quality_score = round(max(0.0, min(1.0, blended_score)), 4)

        # Merge static issues with LLM issues (preserving order, avoiding duplicates)
        merged_issues: List[str] = []
        for issue in static_report.lint_issues + list(review.issues):
            if issue and issue not in merged_issues:
                merged_issues.append(issue)
        review.issues = merged_issues

        review.passed_review = bool(
            review.quality_score >= 0.8 and not static_report.critical_error and review.passed_review
        )

        state.review_feedback = review
        state.action_history.append(self.name)
        state.step_count += 1
        self.log(
            f"Review completed. Static: {static_report.static_score:.2f}, "
            f"LLM: {llm_score:.2f}, Final Quality Score: {review.quality_score:.2f}, "
            f"Passed: {review.passed_review}"
        )
        return state
