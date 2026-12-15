import ast
import os
import sys
import math
import tempfile
import subprocess
import re
import json
import time
from typing import Optional, Set
from schemas.state import TestExecutionResult, TestCaseDetail
from execution.visual_sandbox import (
    _TURTLE_SHIM_CODE,
    detect_unsupported_graphics_library,
    extract_svg_from_text,
)

_BLOCKED_MODULES: Set[str] = {
    "os",
    "subprocess",
    "shutil",
    "socket",
    "ctypes",
    "pty",
    "fcntl",
    "webbrowser",
    "http",
    "urllib",
    "requests",
    "httpx",
    "ftplib",
    "smtplib",
    "telnetlib",
    "importlib",
}

_RESOURCE_LIMIT_SNIPPET = """
def _apply_resource_limits(mem_mb: int, cpu_s: int) -> None:
    try:
        import resource
        cpu_lim = max(1, int(cpu_s))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
        mem_bytes = int(mem_mb) * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            try:
                resource.setrlimit(resource.RLIMIT_DATA, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass
        return
    except ImportError:
        pass
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL

            job = k32.CreateJobObjectW(None, None)
            if job:
                JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
                JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
                JobObjectExtendedLimitInformation = 9
                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.BasicLimitInformation.LimitFlags = (
                    JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_PROCESS_TIME
                )
                info.BasicLimitInformation.PerProcessUserTimeLimit = int(max(1, cpu_s)) * 10_000_000
                info.ProcessMemoryLimit = int(mem_mb) * 1024 * 1024
                k32.SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    ctypes.byref(info),
                    ctypes.sizeof(info),
                )
                k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
        except Exception:
            pass

_apply_resource_limits(__MEM_MB__, __CPU_S__)
"""


def _scan_code_for_unsafe_operations(code: str) -> Optional[str]:
    """
    AST pre-scan that blocks unsafe system/network imports and dynamic __import__
    calls before executing untrusted generated code in the sandbox.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _BLOCKED_MODULES:
                    return f"SecurityError: Disallowed import '{alias.name}' on line {node.lineno}."
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in _BLOCKED_MODULES:
                    return f"SecurityError: Disallowed import from '{node.module}' on line {node.lineno}."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                return f"SecurityError: Disallowed dynamic '__import__' call on line {node.lineno}."
            if isinstance(node.func, ast.Attribute) and node.func.attr == "__import__":
                return f"SecurityError: Disallowed dynamic '__import__' call on line {node.lineno}."
    return None


def run_tests_in_sandbox(
    code: str,
    test_code: str,
    timeout: float = 5.0,
    entry_point: Optional[str] = None,
    memory_limit_mb: int = 512,
) -> TestExecutionResult:
    """
    Executes generated code against unit test code in an isolated temporary environment.
    Safely evaluates individual assertions / test functions and captures stdout, stderr,
    and individual test case pass/fail results.
    """
    if not code or not code.strip():
        return TestExecutionResult(
            passed=False,
            total_tests=0,
            passed_tests=0,
            failed_tests=0,
            test_details=[],
            stdout="",
            stderr="No code provided for execution.",
            error_type="EmptyCodeError"
        )
        
    # Fast deterministic syntax pre-validation
    try:
        compile(code, "<string>", "exec")
    except SyntaxError as e:
        return TestExecutionResult(
            passed=False,
            total_tests=1,
            passed_tests=0,
            failed_tests=1,
            test_details=[TestCaseDetail(name="Syntax Validation", assertion="compile(code)", passed=False, error=f"SyntaxError: {e}")],
            stdout="",
            stderr=f"SyntaxError on line {e.lineno}: {e.msg}\n  {e.text.strip() if e.text else ''}",
            error_type="SyntaxError"
        )

    security_violation = _scan_code_for_unsafe_operations(code)
    if security_violation:
        return TestExecutionResult(
            passed=False,
            total_tests=1,
            passed_tests=0,
            failed_tests=1,
            test_details=[TestCaseDetail(name="Security Pre-Scan", assertion="AST safety check", passed=False, error=security_violation)],
            stdout="",
            stderr=security_violation,
            error_type="SecurityError"
        )

    if not test_code or not test_code.strip():
        return TestExecutionResult(
            passed=True,
            total_tests=0,
            passed_tests=0,
            failed_tests=0,
            test_details=[],
            stdout="Syntax check passed (No unit tests specified).",
            stderr="",
            error_type=None
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        solution_path = os.path.join(tmpdir, "solution.py")
        harness_path = os.path.join(tmpdir, "test_harness.py")
        results_path = os.path.join(tmpdir, "results.json")
        spec_path = os.path.join(tmpdir, "test_spec.txt")
        
        with open(solution_path, "w", encoding="utf-8") as f:
            f.write(code)
            
        with open(spec_path, "w", encoding="utf-8") as f:
            f.write(test_code)

        if entry_point:
            with open(os.path.join(tmpdir, "entry_point.txt"), "w", encoding="utf-8") as ef:
                ef.write(entry_point)

        # Build an isolated execution harness script
        limit_block = (
            _RESOURCE_LIMIT_SNIPPET
            .replace("__MEM_MB__", str(int(memory_limit_mb)))
            .replace("__CPU_S__", str(max(1, int(math.ceil(timeout)))))
        )
        harness_code = """
import sys
import os
import json
import ast
import traceback
""" + limit_block + """
results_path = "results.json"
spec_path = "test_spec.txt"

with open(spec_path, "r", encoding="utf-8") as f:
    raw_test_code = f.read()

results = []

try:
    import solution
    from solution import *
except Exception as e:
    tb = traceback.format_exc()
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"import_error": str(e), "traceback": tb, "tests": []}, f)
    sys.exit(1)

# Check if test code uses def test_
if "def test_" in raw_test_code:
    import pytest
    with open("test_spec.py", "w", encoding="utf-8") as f:
        f.write("from solution import *\\n\\n" + raw_test_code)
        
    code_res = pytest.main(["test_spec.py", "-q"])
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"pytest_mode": True, "passed": (code_res == 0), "tests": []}, f)
elif "def check(" in raw_test_code:
    cand_func = None
    if os.path.exists("entry_point.txt"):
        with open("entry_point.txt", "r", encoding="utf-8") as ep_f:
            ep = ep_f.read().strip()
            if ep and hasattr(solution, ep):
                cand_func = getattr(solution, ep)

    if cand_func is None:
        try:
            with open("solution.py", "r", encoding="utf-8") as sf:
                sol_ast = ast.parse(sf.read())
            top_funcs = [n.name for n in sol_ast.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for fn_name in reversed(top_funcs):
                if hasattr(solution, fn_name):
                    cand_func = getattr(solution, fn_name)
                    break
        except Exception:
            pass

    if cand_func is None:
        for attr_name in dir(solution):
            val = getattr(solution, attr_name)
            if callable(val) and getattr(val, '__module__', None) == 'solution':
                cand_func = val
                break
    if cand_func is None:
        cand_func = getattr(solution, 'solution', None)

    test_globals = dict(globals())
    for attr in dir(solution):
        if not attr.startswith('__'):
            test_globals[attr] = getattr(solution, attr)

    exec(raw_test_code, test_globals)
    check_fn = test_globals.get("check")

    assert_nodes = []
    try:
        tree = ast.parse(raw_test_code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                assert_nodes.append((node.lineno, ast.unparse(node).strip()))
        assert_nodes.sort(key=lambda x: x[0])
    except Exception:
        pass

    passed = False
    err_msg = None
    err_lineno = None
    try:
        if check_fn is not None:
            check_fn(cand_func)
            passed = True
        else:
            err_msg = "TestHarnessError: check function missing"
    except AssertionError as ae:
        tb = traceback.extract_tb(sys.exc_info()[2])
        for frame in reversed(tb):
            if frame.name == "check" or "test_harness" in frame.filename or frame.filename == "<string>":
                err_lineno = frame.lineno
                break
        err_msg = f"AssertionError: {ae}" if str(ae) else "AssertionError: Condition evaluated to False"
    except Exception as ex:
        tb = traceback.extract_tb(sys.exc_info()[2])
        for frame in reversed(tb):
            if frame.name == "check" or "test_harness" in frame.filename or frame.filename == "<string>":
                err_lineno = frame.lineno
                break
        err_msg = f"{type(ex).__name__}: {ex}"

    if assert_nodes:
        failed_found = False
        for idx, (lno, text) in enumerate(assert_nodes, 1):
            if passed:
                results.append({"name": f"Test #{idx}", "assertion": text, "passed": True, "error": None})
            else:
                if not failed_found:
                    if err_lineno is None or lno >= err_lineno:
                        results.append({"name": f"Test #{idx}", "assertion": text, "passed": False, "error": err_msg})
                        failed_found = True
                    else:
                        results.append({"name": f"Test #{idx}", "assertion": text, "passed": True, "error": None})
                else:
                    results.append({"name": f"Test #{idx}", "assertion": text, "passed": False, "error": "Skipped due to prior failure"})
    else:
        results.append({"name": "Test #1", "assertion": "check(candidate)", "passed": passed, "error": err_msg})

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"pytest_mode": False, "tests": results}, f)
else:
    import ast
    statements = None
    try:
        tree = ast.parse(raw_test_code)
        statements = tree.body
    except Exception:
        statements = None

    if statements:
        test_idx = 1
        for stmt in statements:
            stmt_code = ast.unparse(stmt).strip()
            is_assert = isinstance(stmt, ast.Assert)
            try:
                exec(stmt_code, globals())
                if is_assert:
                    results.append({"name": f"Test #{test_idx}", "assertion": stmt_code, "passed": True, "error": None})
                    test_idx += 1
            except AssertionError:
                results.append({"name": f"Test #{test_idx}", "assertion": stmt_code, "passed": False, "error": "AssertionError: Condition evaluated to False"})
                test_idx += 1
            except Exception as ex:
                results.append({"name": f"Test #{test_idx}", "assertion": stmt_code, "passed": False, "error": f"{type(ex).__name__}: {ex}"})
                test_idx += 1
    else:
        lines = [l for l in raw_test_code.splitlines() if l.strip() and not l.strip().startswith("#")]
        for idx, line in enumerate(lines, 1):
            test_info = {"name": f"Test #{idx}", "assertion": line, "passed": False, "error": None}
            try:
                exec(line, globals())
                test_info["passed"] = True
            except AssertionError:
                test_info["error"] = "AssertionError: Condition evaluated to False"
            except Exception as ex:
                test_info["error"] = f"{type(ex).__name__}: {ex}"
            results.append(test_info)
            
    if not results:
        results.append({"name": "Test #1", "assertion": "execution", "passed": True, "error": None})

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"pytest_mode": False, "tests": results}, f)
"""
        with open(harness_path, "w", encoding="utf-8") as f:
            f.write(harness_code)
            
        try:
            result = subprocess.run(
                [sys.executable, harness_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            stdout = result.stdout
            stderr = result.stderr
            
            # Read results.json
            if os.path.exists(results_path):
                with open(results_path, "r", encoding="utf-8") as rf:
                    res_data = json.load(rf)
                    
                if "import_error" in res_data:
                    return TestExecutionResult(
                        passed=False,
                        total_tests=1,
                        passed_tests=0,
                        failed_tests=1,
                        test_details=[TestCaseDetail(name="Import Check", assertion="from solution import *", passed=False, error=res_data["import_error"])],
                        stdout=stdout.strip(),
                        stderr=res_data["traceback"].strip(),
                        error_type="ImportError"
                    )
                    
                if res_data.get("pytest_mode"):
                    pytest_passed = res_data["passed"]
                    test_count = max(1, len(re.findall(r"def test_", test_code)))
                    return TestExecutionResult(
                        passed=pytest_passed,
                        total_tests=test_count,
                        passed_tests=test_count if pytest_passed else 0,
                        failed_tests=0 if pytest_passed else test_count,
                        test_details=[TestCaseDetail(name=f"pytest_suite_{i+1}", assertion=f"test_case_{i+1}", passed=pytest_passed) for i in range(test_count)],
                        stdout=stdout.strip(),
                        stderr=stderr.strip(),
                        error_type=None if pytest_passed else "AssertionError"
                    )
                    
                test_details = []
                passed_cnt = 0
                for t in res_data.get("tests", []):
                    if t["passed"]:
                        passed_cnt += 1
                    test_details.append(TestCaseDetail(
                        name=t["name"],
                        assertion=t["assertion"],
                        passed=t["passed"],
                        error=t.get("error")
                    ))
                    
                total_cnt = len(test_details)
                all_passed = (passed_cnt == total_cnt and total_cnt > 0)
                
                error_type = None
                if not all_passed:
                    first_err = next((t.error for t in test_details if not t.passed and t.error), "AssertionError")
                    error_type = first_err.split(":")[0]
                    if not stderr:
                        first_name = next((t.name for t in test_details if not t.passed and t.error), "Test")
                        stderr = f"{first_name}: {first_err}"
                    
                return TestExecutionResult(
                    passed=all_passed,
                    total_tests=total_cnt,
                    passed_tests=passed_cnt,
                    failed_tests=total_cnt - passed_cnt,
                    test_details=test_details,
                    stdout=stdout.strip(),
                    stderr=stderr.strip(),
                    error_type=error_type
                )
                
            # If results.json wasn't written
            passed = (result.returncode == 0)
            combined_err = f"{stdout}\n{stderr}"
            error_type = "SyntaxError" if "SyntaxError" in combined_err else "RuntimeError"
            return TestExecutionResult(
                passed=passed,
                total_tests=1,
                passed_tests=1 if passed else 0,
                failed_tests=0 if passed else 1,
                test_details=[],
                stdout=stdout.strip(),
                stderr=stderr.strip(),
                error_type=None if passed else error_type
            )
            
        except subprocess.TimeoutExpired:
            return TestExecutionResult(
                passed=False,
                total_tests=1,
                passed_tests=0,
                failed_tests=1,
                test_details=[],
                stdout="",
                stderr=f"Execution timed out after {timeout} seconds (potential infinite loop).",
                error_type="TimeoutError"
            )
        except Exception as e:
            return TestExecutionResult(
                passed=False,
                total_tests=1,
                passed_tests=0,
                failed_tests=1,
                test_details=[],
                stdout="",
                stderr=f"Execution failed to launch: {e}",
                error_type="ExecutionEngineError"
            )


def run_custom_input_in_sandbox(
    code: str,
    custom_input: str,
    timeout: float = 5.0,
    memory_limit_mb: int = 512,
) -> dict:
    """
    Executes a custom function call or input expression against the generated code in a sandbox.
    Returns return_value, stdout, stderr, execution_time_ms, and status.
    """
    if not code or not code.strip():
        return {
            "success": False,
            "return_value": None,
            "stdout": "",
            "stderr": "No code provided to execute.",
            "execution_time_ms": 0.0,
            "error": "EmptyCodeError"
        }

    input_str = custom_input.strip()
    if not input_str:
        return {
            "success": False,
            "return_value": None,
            "stdout": "",
            "stderr": "No custom input provided.",
            "execution_time_ms": 0.0,
            "error": "EmptyInputError"
        }

    security_violation = _scan_code_for_unsafe_operations(code) or _scan_code_for_unsafe_operations(input_str)
    if security_violation:
        return {
            "success": False,
            "return_value": None,
            "stdout": "",
            "stderr": security_violation,
            "execution_time_ms": 0.0,
            "error": "SecurityError"
        }

    # Find the primary function name defined in code if the user passed raw arguments like `"racecar"` or `5`
    func_names = re.findall(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", code)
    primary_func = func_names[0] if func_names else None

    # Check if input_str already calls a function
    has_call = bool(re.search(r"[a-zA-Z_][a-zA-Z0-9_]*\s*\(", input_str))
    
    # If the user passed raw input like '"racecar"' or '5' and a function exists, wrap it in primary_func(...)
    formatted_expr = input_str
    if not has_call and primary_func and not "=" in input_str and not "\n" in input_str:
        formatted_expr = f"{primary_func}({input_str})"

    with tempfile.TemporaryDirectory() as tmpdir:
        solution_path = os.path.join(tmpdir, "solution.py")
        runner_path = os.path.join(tmpdir, "runner.py")
        out_json_path = os.path.join(tmpdir, "output.json")
        
        with open(solution_path, "w", encoding="utf-8") as f:
            f.write(code)

        with open(os.path.join(tmpdir, "input_expr.txt"), "w", encoding="utf-8") as f:
            f.write(formatted_expr)

        limit_block = (
            _RESOURCE_LIMIT_SNIPPET
            .replace("__MEM_MB__", str(int(memory_limit_mb)))
            .replace("__CPU_S__", str(max(1, int(math.ceil(timeout)))))
        )
        runner_code = """
import sys
import io
import json
import time
import traceback
from contextlib import redirect_stdout, redirect_stderr
""" + limit_block + """
out_file = "output.json"
with open("input_expr.txt", "r", encoding="utf-8") as f:
    expr = f.read().strip()

captured_stdout = io.StringIO()
captured_stderr = io.StringIO()
return_val = None
success = False
err_msg = None

start_time = time.perf_counter()

try:
    with redirect_stdout(captured_stdout), redirect_stderr(captured_stderr):
        from solution import *
        
        # Check if expr is a single expression or multiple lines/statements
        try:
            compiled = compile(expr, "<custom_input>", "eval")
            return_val = eval(compiled, globals())
            success = True
        except SyntaxError:
            # Execute as statements
            compiled = compile(expr, "<custom_input>", "exec")
            exec(compiled, globals())
            success = True
            
except Exception as e:
    err_msg = f"{type(e).__name__}: {e}"
    tb = traceback.format_exc()
    captured_stderr.write(tb)
    success = False

elapsed_ms = (time.perf_counter() - start_time) * 1000.0

try:
    # Serialize return_val cleanly
    formatted_val = repr(return_val) if return_val is not None else None
except Exception:
    formatted_val = str(return_val)

res = {
    "success": success,
    "return_value": formatted_val,
    "stdout": captured_stdout.getvalue().strip(),
    "stderr": captured_stderr.getvalue().strip(),
    "execution_time_ms": round(elapsed_ms, 2),
    "error": err_msg,
    "expression_evaluated": expr
}

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(res, f)
"""
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(runner_code)

        try:
            sub = subprocess.run(
                [sys.executable, runner_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            if os.path.exists(out_json_path):
                with open(out_json_path, "r", encoding="utf-8") as rf:
                    return json.load(rf)

            return {
                "success": False,
                "return_value": None,
                "stdout": sub.stdout.strip(),
                "stderr": sub.stderr.strip() or "Runner failed to return output.",
                "execution_time_ms": 0.0,
                "error": "ExecutionError"
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "return_value": None,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout} seconds.",
                "execution_time_ms": timeout * 1000.0,
                "error": "TimeoutError"
            }
        except Exception as ex:
            return {
                "success": False,
                "return_value": None,
                "stdout": "",
                "stderr": f"Sandbox execution error: {ex}",
                "execution_time_ms": 0.0,
                "error": type(ex).__name__
            }


def _uses_matplotlib(code: str) -> bool:
    """Return True if the AST of code imports matplotlib or pylab."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "matplotlib" in code or "pylab" in code
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in ("matplotlib", "pylab"):
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in ("matplotlib", "pylab"):
                return True
    return False


_DEFAULT_PNG_OUTPUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "generated_rangoli")
)


def _save_png_bytes(png_bytes: bytes, output_dir: Optional[str] = None, prefix: str = "rangoli") -> Optional[str]:
    """Persist PNG bytes to the generated output directory and return the absolute path."""
    if not png_bytes:
        return None
    target_dir = output_dir or _DEFAULT_PNG_OUTPUT_DIR
    try:
        os.makedirs(target_dir, exist_ok=True)
        import hashlib
        digest = hashlib.sha256(png_bytes).hexdigest()[:10]
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{ts}_{digest}.png"
        out_path = os.path.join(target_dir, filename)
        with open(out_path, "wb") as f:
            f.write(png_bytes)
        return out_path
    except Exception:
        return None


def run_script_in_sandbox(
    code: str,
    timeout: float = 5.0,
    memory_limit_mb: int = 512,
    save_png: bool = False,
    png_output_dir: Optional[str] = None,
    png_prefix: str = "rangoli",
) -> dict:
    """
    Executes a standalone Python script (text, SVG, turtle, matplotlib, or PIL) in an
    isolated sandbox directory without opening desktop windows.
    Captures stdout, stderr, execution timing, rendered SVG visual output, and
    optionally saves a rendered PNG image to disk (returning png_path).
    """
    if not code or not code.strip():
        return {
            "success": False,
            "stdout": "",
            "stderr": "No code provided to execute.",
            "svg": None,
            "png_path": None,
            "output_type": "error",
            "execution_time_ms": 0.0,
            "error": "EmptyCodeError",
        }

    try:
        compile(code, "<string>", "exec")
    except SyntaxError as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"SyntaxError on line {e.lineno}: {e.msg}\n  {e.text.strip() if e.text else ''}",
            "svg": None,
            "png_path": None,
            "output_type": "error",
            "execution_time_ms": 0.0,
            "error": f"SyntaxError: {e.msg}",
        }

    security_violation = _scan_code_for_unsafe_operations(code)
    if security_violation:
        return {
            "success": False,
            "stdout": "",
            "stderr": security_violation,
            "svg": None,
            "png_path": None,
            "output_type": "error",
            "execution_time_ms": 0.0,
            "error": "SecurityError",
        }

    unsupported_gui = detect_unsupported_graphics_library(code)
    if unsupported_gui:
        return {
            "success": False,
            "stdout": "",
            "stderr": (
                f"Unsupported graphical library '{unsupported_gui}' in browser sandbox. "
                "Desktop GUI windows are not supported; use SVG output, turtle, or matplotlib instead."
            ),
            "svg": None,
            "png_path": None,
            "output_type": "unsupported_graphics",
            "execution_time_ms": 0.0,
            "error": f"UnsupportedGraphicalLibrary: {unsupported_gui}",
        }

    uses_mpl = _uses_matplotlib(code)
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = os.path.join(tmpdir, "solution.py")
        turtle_path = os.path.join(tmpdir, "turtle.py")
        runner_path = os.path.join(tmpdir, "script_runner.py")
        out_json_path = os.path.join(tmpdir, "script_output.json")
        captured_png_file = os.path.join(tmpdir, "_captured_output.png")

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)
        with open(turtle_path, "w", encoding="utf-8") as f:
            f.write(_TURTLE_SHIM_CODE)

        limit_block = (
            _RESOURCE_LIMIT_SNIPPET
            .replace("__MEM_MB__", str(int(memory_limit_mb)))
            .replace("__CPU_S__", str(max(1, int(math.ceil(timeout)))))
        )

        runner_code = """
import os
os.environ["MPLBACKEND"] = "Agg"
import sys
import io
import json
import time
import glob
import traceback
from contextlib import redirect_stdout, redirect_stderr
""" + limit_block + f"""
_USES_MPL = {uses_mpl!r}
_SAVE_PNG = {save_png!r}
""" + """
captured_stdout = io.StringIO()
captured_stderr = io.StringIO()
success = False
err_msg = None
mpl_svgs = []
mpl_png_saved = False
_plt = None

start_time = time.perf_counter()
try:
    with open("solution.py", "r", encoding="utf-8") as sf:
        user_src = sf.read()

    # Pre-configure headless matplotlib when the script imports matplotlib/pylab
    if _USES_MPL:
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as _plt
            from matplotlib.figure import Figure as _MplFigure
            _orig_savefig = _plt.savefig
            _orig_close = _plt.close
            _orig_fig_savefig = _MplFigure.savefig
            _in_capture = [False]

            def _capture_fig_svg(fig):
                global mpl_png_saved
                if fig is None or _in_capture[0]:
                    return
                _in_capture[0] = True
                try:
                    # Only capture figures that actually contain drawn axes/artists
                    if not fig.axes and not fig.patches and not fig.lines and not fig.texts:
                        return
                    buf = io.StringIO()
                    _orig_fig_savefig(fig, buf, format="svg", bbox_inches="tight")
                    svg_val = buf.getvalue()
                    if svg_val and svg_val not in mpl_svgs:
                        mpl_svgs.append(svg_val)
                    if _SAVE_PNG:
                        _orig_fig_savefig(
                            fig,
                            "_captured_output.png",
                            format="png",
                            dpi=150,
                            bbox_inches="tight",
                            facecolor=fig.get_facecolor(),
                        )
                        mpl_png_saved = True
                finally:
                    _in_capture[0] = False

            def _headless_show(*args, **kwargs):
                for fignum in list(_plt.get_fignums()):
                    fig = _plt.figure(fignum)
                    _capture_fig_svg(fig)
                    _orig_close(fig)

            def _headless_savefig(*args, **kwargs):
                res = _orig_savefig(*args, **kwargs)
                if _plt.get_fignums():
                    _capture_fig_svg(_plt.gcf())
                return res

            def _headless_fig_savefig(self, *args, **kwargs):
                res = _orig_fig_savefig(self, *args, **kwargs)
                _capture_fig_svg(self)
                return res

            def _headless_close(fig=None):
                try:
                    if fig == "all":
                        for fignum in list(_plt.get_fignums()):
                            _capture_fig_svg(_plt.figure(fignum))
                    elif fig is None:
                        if _plt.get_fignums():
                            _capture_fig_svg(_plt.gcf())
                    elif isinstance(fig, int):
                        if fig in _plt.get_fignums():
                            _capture_fig_svg(_plt.figure(fig))
                    elif hasattr(fig, "axes"):
                        _capture_fig_svg(fig)
                except Exception:
                    pass
                return _orig_close(fig)

            _plt.show = _headless_show
            _plt.savefig = _headless_savefig
            _plt.close = _headless_close
            _MplFigure.savefig = _headless_fig_savefig
        except Exception as _mpl_exc:
            captured_stderr.write(f"[Sandbox] Matplotlib headless setup failed: {_mpl_exc}\\n")
            _plt = None

    with redirect_stdout(captured_stdout), redirect_stderr(captured_stderr):
        exec_globals = {"__name__": "__main__", "__file__": "solution.py"}
        exec(compile(user_src, "solution.py", "exec"), exec_globals)
    if "turtle" in sys.modules:
        try:
            sys.modules["turtle"].done()
        except Exception:
            pass
    if _plt is not None and _plt.get_fignums():
        for fignum in list(_plt.get_fignums()):
            fig = _plt.figure(fignum)
            _capture_fig_svg(fig)
            _orig_close(fig)
    success = True
except Exception as e:
    err_msg = f"{type(e).__name__}: {e}"
    captured_stderr.write(traceback.format_exc())
    success = False

elapsed_ms = (time.perf_counter() - start_time) * 1000.0

svg_content = None
if mpl_svgs:
    svg_content = "\\n".join(mpl_svgs)
elif os.path.exists("_turtle_output.svg"):
    with open("_turtle_output.svg", "r", encoding="utf-8") as tf:
        svg_content = tf.read().strip()
else:
    for svg_file in sorted(glob.glob("*.svg")):
        with open(svg_file, "r", encoding="utf-8") as uf:
            svg_content = uf.read().strip()
            break

png_file_found = None
if mpl_png_saved and os.path.exists("_captured_output.png"):
    png_file_found = "_captured_output.png"
elif _SAVE_PNG:
    for pfile in sorted(glob.glob("*.png")):
        if os.path.isfile(pfile) and os.path.getsize(pfile) > 0:
            png_file_found = pfile
            break

res = {
    "success": success,
    "stdout": captured_stdout.getvalue(),
    "stderr": captured_stderr.getvalue().strip(),
    "svg": svg_content,
    "png_file": png_file_found,
    "execution_time_ms": round(elapsed_ms, 2),
    "error": err_msg,
}
with open("script_output.json", "w", encoding="utf-8") as f:
    json.dump(res, f)
"""
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(runner_code)

        try:
            sub = subprocess.run(
                [sys.executable, runner_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            if os.path.exists(out_json_path):
                with open(out_json_path, "r", encoding="utf-8") as rf:
                    data = json.load(rf)
                raw_stdout = data.get("stdout", "") or ""
                svg_out = data.get("svg")
                saved_png_path = None
                png_rel = data.get("png_file")
                if save_png and png_rel:
                    cand_png = os.path.join(tmpdir, png_rel)
                    if os.path.isfile(cand_png):
                        with open(cand_png, "rb") as pf:
                            saved_png_path = _save_png_bytes(
                                pf.read(),
                                output_dir=png_output_dir,
                                prefix=png_prefix,
                            )
                if not svg_out and raw_stdout:
                    extracted_svg, remaining_stdout = extract_svg_from_text(raw_stdout)
                    if extracted_svg:
                        svg_out = extracted_svg
                        raw_stdout = remaining_stdout
                    else:
                        raw_stdout = raw_stdout.rstrip()
                else:
                    raw_stdout = raw_stdout.rstrip()

                if not data.get("success", False):
                    out_type = "error"
                elif svg_out or saved_png_path:
                    out_type = "svg" if svg_out else "png"
                elif raw_stdout:
                    out_type = "text"
                else:
                    out_type = "none"

                return {
                    "success": bool(data.get("success", False)),
                    "stdout": raw_stdout,
                    "stderr": data.get("stderr", ""),
                    "svg": svg_out,
                    "png_path": saved_png_path,
                    "output_type": out_type,
                    "execution_time_ms": float(data.get("execution_time_ms", 0.0)),
                    "error": data.get("error"),
                }

            return {
                "success": False,
                "stdout": sub.stdout.strip(),
                "stderr": sub.stderr.strip() or "Script runner failed to produce output.",
                "svg": None,
                "png_path": None,
                "output_type": "error",
                "execution_time_ms": 0.0,
                "error": "ExecutionError",
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout} seconds.",
                "svg": None,
                "png_path": None,
                "output_type": "error",
                "execution_time_ms": timeout * 1000.0,
                "error": "TimeoutError",
            }
        except Exception as ex:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Sandbox execution error: {ex}",
                "svg": None,
                "png_path": None,
                "output_type": "error",
                "execution_time_ms": 0.0,
                "error": type(ex).__name__,
            }
