"""Comprehensive tests for the dynamic AI-based Rangoli generator, PNG capture,
visual validation, multi-agent integration, RL orchestrator compatibility, and API serving."""

import os
import tempfile

from fastapi.testclient import TestClient
from PIL import Image

from Agents.coding_agent import CodingAgent
from Agents.planning_agent import PlanningAgent
from Agents.requirement_analyzer import RequirementAnalyzerAgent
from Agents.self_repair_agent import SelfRepairAgent
from Agents.testing_agent import TestingAgent
from execution.pytest_runner import run_script_in_sandbox
from execution.rangoli_generator import (
    build_rangoli_script_from_spec,
    is_rangoli_requirement,
    parse_rangoli_constraints,
)
from execution.visual_validator import validate_rangoli_image
from frontend.app import app
from orchestrator.rl_orchestrator import MultiAgentCodingEnv
from schemas.state import ProjectState

client = TestClient(app)


def test_parse_rich_rangoli_constraints():
    p_flower = parse_rangoli_constraints("Draw a flower Rangoli with 8 petals, each having a different colour.")
    assert p_flower["primary_motif"] == "flower"
    assert p_flower["petal_count"] == 8
    assert p_flower["distinct_petal_colors"] is True
    assert p_flower["uses_dynamic_engine"] is True

    p_lotus = parse_rangoli_constraints("Create a lotus Rangoli with 12 symmetrical petals.")
    assert p_lotus["primary_motif"] == "lotus"
    assert p_lotus["petal_count"] == 12

    p_peacock = parse_rangoli_constraints("Generate a peacock Rangoli with detailed feathers.")
    assert p_peacock["primary_motif"] == "peacock"
    assert "feathers" in p_peacock["decorations"]

    p_butterfly = parse_rangoli_constraints("Draw a butterfly Rangoli with colourful wings.")
    assert p_butterfly["primary_motif"] == "butterfly"

    p_geo = parse_rangoli_constraints("Create a geometric Rangoli with 8-fold rotational symmetry.")
    assert p_geo["primary_motif"] == "geometric"
    assert p_geo["symmetry_folds"] == 8

    p_dot = parse_rangoli_constraints("Generate a traditional Indian dotted Rangoli using a 7×7 dot grid.")
    assert p_dot["rows"] == 7 and p_dot["cols"] == 7
    assert p_dot["grid_explicit"] is True

    p_diwali = parse_rangoli_constraints("Create a Diwali Rangoli with flowers, diyas and decorative elements.")
    assert p_diwali["primary_motif"] == "diwali"
    assert "diyas" in p_diwali["decorations"]

    p_heart = parse_rangoli_constraints("Generate a heart-shaped Rangoli with decorative borders.")
    assert p_heart["primary_motif"] == "heart"
    assert p_heart["shape"] == "heart"
    assert "border" in p_heart["decorations"]


def test_visual_validator_rejects_blank_and_missing():
    # Missing file
    r_missing = validate_rangoli_image("/nonexistent/path/rangoli.png")
    assert r_missing["valid"] is False
    assert r_missing["error_type"] == "MissingVisualOutput"

    with tempfile.TemporaryDirectory() as tmpdir:
        # Solid blank white image
        blank_path = os.path.join(tmpdir, "blank.png")
        Image.new("RGB", (600, 600), (255, 255, 255)).save(blank_path)
        r_blank = validate_rangoli_image(blank_path)
        assert r_blank["valid"] is False
        assert r_blank["error_type"] == "BlankImageError"

        # Tiny image
        tiny_path = os.path.join(tmpdir, "tiny.png")
        Image.new("RGB", (100, 100), (20, 10, 40)).save(tiny_path)
        r_tiny = validate_rangoli_image(tiny_path)
        assert r_tiny["valid"] is False


def test_testing_agent_rejects_blank_matplotlib_figure():
    blank_code = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(6, 6))\n"
        "ax.axis('off')\n"
        "plt.show()\n"
    )
    state = ProjectState(
        raw_requirement="Draw a flower Rangoli with 8 petals",
        code=blank_code,
    )
    state = TestingAgent().run(state)
    assert state.test_result is not None
    assert state.test_result.passed is False
    assert state.test_result.error_type in ("BlankImageError", "MissingVisualOutput")

    # Self-repair regenerates a valid visual Rangoli script
    state = SelfRepairAgent().run(state)
    state = TestingAgent().run(state)
    assert state.test_result.passed is True
    assert state.visual_png_path is not None
    assert os.path.isfile(state.visual_png_path)


def test_serve_generated_rangoli_image_endpoint_and_security():
    spec = parse_rangoli_constraints("Draw a lotus Rangoli with 10 petals")
    code = build_rangoli_script_from_spec(spec)
    res = run_script_in_sandbox(code=code, timeout=20.0, save_png=True)
    assert res["success"] is True, res["stderr"]
    png_path = res["png_path"]
    assert png_path and os.path.isfile(png_path)

    filename = os.path.basename(png_path)
    resp = client.get(f"/api/rangoli_images/{filename}")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert len(resp.content) > 5000

    # Path traversal blocked
    bad_resp = client.get("/api/rangoli_images/..%2Fapp.py")
    assert bad_resp.status_code in (400, 404)


def test_rl_orchestrator_observation_space_preserved():
    env = MultiAgentCodingEnv(max_steps=8, simulated=True)
    obs, info = env.reset()
    assert obs.shape == (15,)
    assert len(env.get_action_mask()) == 8


def test_full_agents_pipeline_on_dynamic_prompt():
    prompt = "Draw a flower Rangoli with 8 petals, each having a different colour."
    state = ProjectState(raw_requirement=prompt)
    assert is_rangoli_requirement(prompt) is True

    state = RequirementAnalyzerAgent().run(state)
    assert state.rangoli_design is not None
    assert state.rangoli_design["distinct_petal_colors"] is True
    assert state.rangoli_design["petal_count"] == 8

    state = CodingAgent().run(state)
    state = TestingAgent().run(state)
    assert state.test_result is not None
    assert state.test_result.passed is True, state.test_result.stderr
    assert state.visual_png_path is not None and os.path.isfile(state.visual_png_path)
    assert state.visual_validation is not None and state.visual_validation["valid"] is True
    assert state.visual_validation["distinct_hue_buckets"] >= 4
