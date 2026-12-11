"""Tests for standalone script execution, browser-compatible visual SVG rendering, and existing APIs."""

from fastapi.testclient import TestClient

from execution.pytest_runner import run_custom_input_in_sandbox, run_script_in_sandbox, run_tests_in_sandbox
from execution.visual_sandbox import is_standalone_script, is_visual_or_standalone_requirement
from frontend.app import app

client = TestClient(app)


def test_existing_function_and_custom_input_preserved():
    code = (
        "def is_palindrome(s: str) -> bool:\n"
        "    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n"
        "    return cleaned == cleaned[::-1]\n"
    )
    unit_res = run_tests_in_sandbox(
        code=code,
        test_code="assert is_palindrome('racecar') is True\nassert is_palindrome('hello') is False",
    )
    assert unit_res.passed is True
    assert unit_res.passed_tests == 2

    custom_res = client.post(
        "/api/run_custom_input",
        json={"code": code, "custom_input": "is_palindrome('A man, a plan, a canal: Panama')"},
    )
    assert custom_res.status_code == 200
    data = custom_res.json()
    assert data["success"] is True
    assert data["return_value"] == "True"


def test_run_script_text_output():
    code = "for i in range(1, 4):\n    print(f'Line {i}')\n"
    resp = client.post("/api/run_script", json={"code": code})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["output_type"] == "text"
    assert "Line 1" in data["stdout"]
    assert "Line 3" in data["stdout"]
    assert data["svg"] is None


def test_run_script_svg_stdout():
    code = (
        "svg = '''<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 200 200\">"
        "<rect x=\"50\" y=\"50\" width=\"100\" height=\"50\" fill=\"yellow\"/>"
        "<rect x=\"50\" y=\"100\" width=\"100\" height=\"50\" fill=\"blue\"/>"
        "</svg>'''\n"
        "print(svg)\n"
    )
    resp = client.post("/api/run_script", json={"code": code})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["output_type"] == "svg"
    assert data["svg"] is not None
    assert "<svg" in data["svg"]
    assert "yellow" in data["svg"]
    assert "blue" in data["svg"]


def test_run_script_turtle_headless_svg():
    code = (
        "import turtle\n"
        "t = turtle.Turtle()\n"
        "t.fillcolor('yellow')\n"
        "t.begin_fill()\n"
        "for _ in range(4):\n"
        "    t.forward(80)\n"
        "    t.left(90)\n"
        "t.end_fill()\n"
        "t.penup()\n"
        "t.goto(40, 40)\n"
        "t.dot(12, 'blue')\n"
        "turtle.done()\n"
    )
    resp = client.post("/api/run_script", json={"code": code})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["output_type"] == "svg"
    assert "<svg" in data["svg"]
    assert "<polygon" in data["svg"]
    assert "<circle" in data["svg"]
    assert "yellow" in data["svg"]
    assert "blue" in data["svg"]


def test_run_script_syntax_and_runtime_errors():
    bad_syntax = client.post("/api/run_script", json={"code": "def broken(:\n    pass"})
    assert bad_syntax.status_code == 200
    s_data = bad_syntax.json()
    assert s_data["success"] is False
    assert s_data["output_type"] == "error"
    assert "SyntaxError" in (s_data["error"] or s_data["stderr"])

    runtime_err = client.post("/api/run_script", json={"code": "x = 1 / 0"})
    assert runtime_err.status_code == 200
    r_data = runtime_err.json()
    assert r_data["success"] is False
    assert "ZeroDivisionError" in (r_data["error"] or r_data["stderr"])


def test_run_script_timeout():
    resp = client.post("/api/run_script", json={"code": "while True:\n    pass", "timeout": 0.5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is False
    assert data["error"] == "TimeoutError"
    assert "timed out" in data["stderr"].lower()


def test_visual_detection_helpers():
    assert is_visual_or_standalone_requirement(
        "Write a program to pop up a square in the center of the screen filled with two colors, yellow and blue."
    ) is True
    assert is_visual_or_standalone_requirement(
        "Write a program to draw a rangoli with 5 × 7 dots."
    ) is True
    assert is_visual_or_standalone_requirement(
        "def is_palindrome(s: str) -> bool:\n    '''Check palindrome'''"
    ) is False
    assert is_standalone_script("import turtle\nturtle.forward(10)") is True
    assert is_standalone_script("def add(a, b):\n    return a + b") is False


def test_frontend_visual_elements_present():
    html = client.get("/").text
    assert "editor-run-btn" in html
    assert "playground-visual-box" in html
    assert "playground-visual-canvas" in html
    assert "playground-output-val" in html
    assert "playground-err-box" in html


def test_unsupported_graphics_library():
    for code in (
        "import tkinter as tk\nroot = tk.Tk()\nroot.mainloop()\n",
        "import pygame\npygame.init()\n",
    ):
        res = run_script_in_sandbox(code=code, timeout=2.0)
        assert res["success"] is False
        assert res["output_type"] == "unsupported_graphics"
        assert "UnsupportedGraphicalLibrary" in (res["error"] or "")


def test_intentional_no_output():
    res = run_script_in_sandbox(code="x = 42\ny = x * 2\n")
    assert res["success"] is True
    assert res["output_type"] == "none"
    assert res["stdout"] == ""
    assert res["svg"] is None


def test_multiline_and_calculated_stdout():
    res = run_script_in_sandbox(
        code="total = sum(range(1, 6))\nprint('Sum:', total)\nprint('Done')\n"
    )
    assert res["success"] is True
    assert res["output_type"] == "text"
    assert "Sum: 15" in res["stdout"]
    assert "Done" in res["stdout"]


def test_matplotlib_chart_if_available():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    code = (
        "import matplotlib.pyplot as plt\n"
        "plt.bar(['A', 'B', 'C'], [3, 7, 5])\n"
        "plt.title('Sample Chart')\n"
        "plt.show()\n"
    )
    res = run_script_in_sandbox(code=code, timeout=8.0)
    assert res["success"] is True
    assert res["output_type"] == "svg"
    assert res["svg"] is not None and "<svg" in res["svg"]
