"""Tests for rangoli (kolam) dot-grid detection, visual rendering, and multi-agent integration."""

from fastapi.testclient import TestClient

from Agents.coding_agent import CodingAgent
from Agents.requirement_analyzer import RequirementAnalyzerAgent
from Agents.self_repair_agent import SelfRepairAgent
from Agents.testing_agent import TestingAgent
from execution.pytest_runner import run_script_in_sandbox
from execution.rangoli_generator import (
    RANGOLI_CATEGORIES,
    build_rangoli_script,
    detect_rangoli_category,
    is_rangoli_requirement,
    parse_rangoli_constraints,
    parse_rangoli_grid,
)
from execution.visual_sandbox import is_standalone_script, is_visual_requirement
from frontend.app import app
from schemas.state import ProjectState

client = TestClient(app)


def test_is_rangoli_requirement():
    assert is_rangoli_requirement("Draw a rangoli with 5×7 dots") is True
    assert is_rangoli_requirement("Write a program to draw a kolam of 7x7 dots") is True
    assert is_rangoli_requirement("Create a muggu pattern with 5 rows and 7 columns") is True
    assert is_rangoli_requirement("Draw an alpona rangoli") is True

    # Non-rangoli / function contract prompts must remain False
    assert is_rangoli_requirement("def draw_rangoli(rows, cols):\n    '''Doc'''") is False
    assert is_rangoli_requirement("Write a python function to check palindrome") is False
    assert is_rangoli_requirement("Draw a square filled with yellow and blue") is False
    assert is_rangoli_requirement("Print a 5x7 star pattern") is False


def test_parse_rangoli_grid():
    assert parse_rangoli_grid("Draw a rangoli with 5×7 dots") == (5, 7)
    assert parse_rangoli_grid("Draw a rangoli with 5x7 dots") == (5, 7)
    assert parse_rangoli_grid("Draw a rangoli with 5 x 7 dots") == (5, 7)
    assert parse_rangoli_grid("Draw a kolam using 5 rows by 7 columns") == (5, 7)
    assert parse_rangoli_grid("Draw a rangoli with 7 columns and 5 rows") == (5, 7)
    assert parse_rangoli_grid("Draw a rangoli with 6 by 4 dots") == (6, 4)
    assert parse_rangoli_grid("Draw a rangoli with 7 dots") == (7, 7)
    assert parse_rangoli_grid("Draw a traditional rangoli") == (5, 7)


def test_build_rangoli_script_renders_svg_5x7():
    code = build_rangoli_script(5, 7)
    assert is_standalone_script(code) is True
    assert "matplotlib" in code
    assert "plt.show()" in code
    assert "draw_rangoli(5, 7)" in code
    assert "{rows} × {cols} Dot Grid" in code

    res = run_script_in_sandbox(code=code, timeout=12.0)
    assert res["success"] is True
    assert res["output_type"] == "svg"
    assert res["svg"] is not None
    assert "<svg" in res["svg"]
    assert len(res["svg"]) > 20000  # Rich decorative vector drawing, not trivial dots


def test_rangoli_renders_multiple_grid_sizes():
    for rows, cols in ((3, 5), (4, 6), (7, 7)):
        code = build_rangoli_script(rows, cols)
        res = run_script_in_sandbox(code=code, timeout=12.0)
        assert res["success"] is True, f"Failed for {rows}x{cols}: {res['stderr']}"
        assert res["output_type"] == "svg"
        assert res["svg"] is not None and "<svg" in res["svg"]


def test_testing_agent_rejects_dot_printing_only_for_rangoli():
    dot_only_code = (
        "rows, cols = 5, 7\n"
        "for _ in range(rows):\n"
        "    print(' '.join(['*'] * cols))\n"
    )
    state = ProjectState(
        raw_requirement="Draw a rangoli with 5×7 dots",
        code=dot_only_code,
    )
    state = TestingAgent().run(state)
    assert state.test_result is not None
    assert state.test_result.passed is False
    assert state.test_result.error_type == "MissingVisualOutput"
    assert state.visual_svg is None


def test_self_repair_fixes_dot_printing_rangoli():
    dot_only_code = (
        "rows, cols = 5, 7\n"
        "for _ in range(rows):\n"
        "    print('* ' * cols)\n"
    )
    state = ProjectState(
        raw_requirement="Draw a rangoli with 5×7 dots",
        code=dot_only_code,
    )
    state = TestingAgent().run(state)
    assert state.test_result.passed is False

    state = SelfRepairAgent().run(state)
    assert "matplotlib" in state.code

    state = TestingAgent().run(state)
    assert state.test_result.passed is True
    assert state.visual_svg is not None and "<svg" in state.visual_svg


def test_agents_rangoli_pipeline():
    state = ProjectState(raw_requirement="Draw a rangoli with 5×7 dots")
    state = RequirementAnalyzerAgent().run(state)
    assert state.structured_requirement is not None
    assert "5x7" in state.structured_requirement.summary

    state = CodingAgent().run(state)
    assert "draw_rangoli" in state.code
    assert "5" in state.code and "7" in state.code

    state = TestingAgent().run(state)
    assert state.test_result is not None
    assert state.test_result.passed is True
    assert state.visual_svg is not None
    assert "<svg" in state.visual_svg


def test_api_run_script_rangoli_svg():
    code = build_rangoli_script(5, 7)
    resp = client.post("/api/run_script", json={"code": code, "timeout": 12.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["output_type"] == "svg"
    assert data["svg"] is not None and "<svg" in data["svg"]


def test_normal_visual_and_coding_unchanged():
    assert is_visual_requirement("Draw a colorful mandala") is True
    assert is_visual_requirement("def add(a: int, b: int) -> int:\n    '''add'''") is False


def test_detect_rangoli_category_and_separation():
    assert detect_rangoli_category("Draw a dot-based muggu with 5x7 dots") == "dot_based_muggu"
    assert detect_rangoli_category("Create a traditional rangoli with 7x7 pulli") == "dot_based_muggu"
    assert detect_rangoli_category("Draw a floral lotus rangoli with 12 petals") == "floral_rangoli"
    assert detect_rangoli_category("Create a sikku kolam with continuous interlaced loops") == "sikku_kambi_kolam"
    assert detect_rangoli_category("Draw a kambi kolam pattern on a diamond grid") == "sikku_kambi_kolam"
    assert detect_rangoli_category("Generate a geometric symmetrical star rangoli with 8-fold symmetry") == "geometric_symmetrical"

    # Non-Rangoli prompts must always return None
    assert detect_rangoli_category("Write a python function to check palindrome") is None
    assert detect_rangoli_category("def draw_floral_rangoli(petals):\n    pass") is None
    assert detect_rangoli_category("Draw a flower using turtle") is None
    assert detect_rangoli_category("Implement a star graph traversal algorithm") is None


def test_parse_rangoli_constraints_explicit_and_deterministic():
    c1 = parse_rangoli_constraints("Draw a floral rangoli with 12 petals in red and gold with 6-fold symmetry")
    assert c1["category"] == "floral_rangoli"
    assert c1["petal_count"] == 12
    assert c1["symmetry_folds"] == 6
    assert "#E71D36" in c1["colors"]
    assert "#F4C430" in c1["colors"]

    c2 = parse_rangoli_constraints("Draw a sikku kolam with 5x5 diamond grid")
    assert c2["category"] == "sikku_kambi_kolam"
    assert c2["rows"] == 5 and c2["cols"] == 5
    assert c2["layout"] == "diamond"

    # Deterministic variant for identical prompts
    c3a = parse_rangoli_constraints("Draw a rangoli")
    c3b = parse_rangoli_constraints("Draw a rangoli")
    assert c3a["variant"] == c3b["variant"]


def test_four_categories_render_distinct_svgs():
    svgs = {}
    for cat in RANGOLI_CATEGORIES:
        code = build_rangoli_script(rows=5, cols=5, category=cat, variant=0)
        res = run_script_in_sandbox(code=code, timeout=12.0)
        assert res["success"] is True, f"{cat} failed: {res['stderr']}"
        assert res["output_type"] == "svg"
        assert res["svg"] is not None and "<svg" in res["svg"]
        svgs[cat] = res["svg"]

    # Every category must produce a genuinely distinct SVG output
    unique_svgs = set(svgs.values())
    assert len(unique_svgs) == len(RANGOLI_CATEGORIES)


def test_explicit_constraints_reflected_in_generated_code():
    code = build_rangoli_script(
        category="floral_rangoli",
        petal_count=16,
        colors=["#E71D36", "#F4C430"],
    )
    assert "draw_floral_rangoli(16," in code
    assert "#E71D36" in code
    assert "#F4C430" in code

    geo_code = build_rangoli_script(
        category="geometric_symmetrical",
        symmetry_folds=10,
    )
    assert "draw_geometric_rangoli(10)" in geo_code


def test_matplotlib_savefig_then_close_captured():
    code = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0, 1, 2], [0, 2, 1])\n"
        "fig.savefig('chart.png')\n"
        "plt.close(fig)\n"
    )
    res = run_script_in_sandbox(code=code, timeout=10.0)
    assert res["success"] is True, res["stderr"]
    assert res["output_type"] == "svg"
    assert res["svg"] is not None and "<svg" in res["svg"]


def test_matplotlib_from_import_captured():
    code = (
        "from pylab import plot, title, close\n"
        "plot([1, 2, 3], [3, 1, 4])\n"
        "title('Pylab Test')\n"
        "close('all')\n"
    )
    res = run_script_in_sandbox(code=code, timeout=10.0)
    assert res["success"] is True, res["stderr"]
    assert res["output_type"] == "svg"
    assert res["svg"] is not None and "<svg" in res["svg"]


def test_turtle_stamp_and_poly_recording():
    code = (
        "import turtle\n"
        "t = turtle.Turtle()\n"
        "t.begin_poly()\n"
        "for _ in range(4):\n"
        "    t.forward(50)\n"
        "    t.left(90)\n"
        "t.end_poly()\n"
        "poly = t.get_poly()\n"
        "assert len(poly) == 5, f'Expected 5 vertices, got {len(poly)}'\n"
        "t.penup()\n"
        "t.goto(100, 100)\n"
        "sid = t.stamp()\n"
        "assert sid == 1\n"
        "print('POLY_LEN', len(poly))\n"
        "turtle.done()\n"
    )
    res = run_script_in_sandbox(code=code, timeout=5.0)
    assert res["success"] is True, res["stderr"]
    assert res["output_type"] == "svg"
    assert "<polygon" in res["svg"]
    assert "POLY_LEN 5" in res["stdout"]


def test_turtle_stamp_only_produces_svg():
    code = (
        "import turtle\n"
        "t = turtle.Turtle()\n"
        "t.penup()\n"
        "t.color('red', 'gold')\n"
        "t.stamp()\n"
        "turtle.done()\n"
    )
    res = run_script_in_sandbox(code=code, timeout=5.0)
    assert res["success"] is True, res["stderr"]
    assert res["output_type"] == "svg"
    assert "<polygon" in res["svg"]


def test_agents_floral_and_sikku_pipeline():
    for prompt, expected_cat in (
        ("Draw a floral rangoli with 10 petals in pink and gold", "floral_rangoli"),
        ("Create a sikku kolam on a 5x5 diamond grid", "sikku_kambi_kolam"),
    ):
        state = ProjectState(raw_requirement=prompt)
        state = RequirementAnalyzerAgent().run(state)
        assert expected_cat in " ".join(state.structured_requirement.inputs)

        state = CodingAgent().run(state)
        state = TestingAgent().run(state)
        assert state.test_result is not None
        assert state.test_result.passed is True
        assert state.visual_svg is not None and "<svg" in state.visual_svg
