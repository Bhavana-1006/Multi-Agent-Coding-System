"""Regression tests for traditional Telugu Chukkala Muggu generation, geometry uniqueness,
dot arrangement parsing, multi-agent integration, and non-regression of floral/geometric Rangoli."""

import json
import os

import numpy as np
from PIL import Image

from Agents.coding_agent import CodingAgent
from Agents.planning_agent import PlanningAgent
from Agents.requirement_analyzer import RequirementAnalyzerAgent
from Agents.testing_agent import TestingAgent
from execution.pytest_runner import run_script_in_sandbox
from execution.rangoli_generator import (
    build_rangoli_script_from_spec,
    parse_rangoli_constraints,
)
from execution.visual_validator import validate_rangoli_image
from schemas.state import ProjectState


def _extract_meta(stdout: str) -> dict:
    for line in (stdout or "").splitlines():
        if line.startswith("__MUGGU_META__:"):
            return json.loads(line.split("__MUGGU_META__:", 1)[1].strip())
    return {}


def test_parse_chukkala_muggu_arrangements_and_patterns():
    cases = [
        ("Draw a 5×5 Chukkala Muggu using straight connecting lines.", "square", [5, 5, 5, 5, 5], "straight_line", "straight", False),
        ("Generate a 7×7 Chukkala Muggu with curved interlocking loops.", "square", [7, 7, 7, 7, 7, 7, 7], "interlocking_curved", "curved", False),
        ("Create a 9×9 diamond-shaped dot-grid Muggu.", "diamond", [1, 3, 5, 7, 9, 7, 5, 3, 1], "diamond_muggu", "mixed", False),
        ("Draw a 5-4-3-2-1 dot arrangement Muggu.", "diamond", [1, 2, 3, 4, 5, 4, 3, 2, 1], "diamond_muggu", "mixed", False),
        ("Create a 7-6-5-4-3-2-1 diamond dot Muggu.", "diamond", [1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1], "diamond_muggu", "mixed", False),
        ("Generate a 9×9 continuous-loop Sikku Kolam.", "square", [9] * 9, "sikku_continuous", "continuous_loop", True),
        ("Generate a floral Chukkala Muggu using 9×9 dots.", "square", [9] * 9, "floral_muggu", "curved", False),
        ("Draw a star-shaped traditional Muggu on a 7×7 grid.", "square", [7] * 7, "star_muggu", "straight", False),
        ("Draw a symmetrical Telugu Sankranti Muggu.", "square", [7] * 7, "sankranti", "mixed", False),
        ("Draw a custom 1-3-5-7-5-3-1 dot arrangement Chukkala Muggu.", "custom_sequence", [1, 3, 5, 7, 5, 3, 1], "diamond_muggu", "mixed", False),
    ]
    for prompt, exp_arr, exp_rows, exp_pat, exp_line, exp_loop in cases:
        spec = parse_rangoli_constraints(prompt)
        assert spec["is_chukkala_muggu"] is True, prompt
        assert spec["uses_dynamic_engine"] is True, prompt
        assert spec["dot_arrangement"] == exp_arr, prompt
        assert spec["dot_row_counts"] == exp_rows, prompt
        assert spec["muggu_pattern"] == exp_pat, prompt
        assert spec["line_style"] == exp_line, prompt
        assert spec["continuous_loop"] is exp_loop, prompt


def test_ten_dot_grid_prompts_produce_distinct_geometries_and_images():
    prompts = [
        "Draw a 3×3 Chukkala Muggu with straight connecting lines.",
        "Draw a 5×5 Chukkala Muggu using straight connecting lines.",
        "Generate a 7×7 Chukkala Muggu with curved interlocking loops.",
        "Create a 9×9 diamond-shaped dot-grid Muggu.",
        "Draw a 5-4-3-2-1 diamond-shaped traditional Muggu.",
        "Create a 7-6-5-4-3-2-1 diamond dot Muggu.",
        "Generate a 5×5 continuous-loop Sikku Kolam.",
        "Generate a 9×9 continuous-loop Sikku Kolam.",
        "Generate a floral Chukkala Muggu using 9×9 dots.",
        "Draw a star-shaped traditional Muggu on a 7×7 grid.",
    ]
    signatures = set()
    images = {}
    for prompt in prompts:
        spec = parse_rangoli_constraints(prompt)
        code = build_rangoli_script_from_spec(spec)
        res = run_script_in_sandbox(code=code, timeout=25.0, save_png=True)
        assert res["success"] is True, f"{prompt}: {res.get('stderr')}"
        png_path = res["png_path"]
        assert png_path and os.path.isfile(png_path)
        meta = _extract_meta(res.get("stdout", ""))
        assert meta.get("dot_count") == sum(spec["dot_row_counts"])
        assert meta.get("path_count", 0) > 0
        assert meta.get("unique_coord_count", 0) >= 2
        val = validate_rangoli_image(png_path=png_path, design_spec=spec, code=code)
        assert val["valid"] is True, f"{prompt}: {val['summary']}"
        signatures.add(meta["geometry_signature"])
        images[prompt] = np.asarray(Image.open(png_path).convert("RGB").resize((128, 128)), dtype=np.float32)

    # All 10 prompts must produce strictly unique geometry signatures
    assert len(signatures) == len(prompts)

    # Confirm clearly distinct rendered pixels between key prompt pairs
    p_5x5 = prompts[1]
    p_7x7 = prompts[2]
    p_diamond_9 = prompts[3]
    p_diamond_5 = prompts[4]
    p_sikku_9 = prompts[7]
    for a, b in ((p_5x5, p_7x7), (p_5x5, p_diamond_5), (p_diamond_9, p_sikku_9), (p_7x7, p_sikku_9)):
        diff = float(np.mean(np.abs(images[a] - images[b])))
        assert diff > 10.0, f"Expected visually distinct images for {a!r} vs {b!r}, got diff={diff:.2f}"


def test_chukkala_muggu_full_agents_pipeline():
    prompt = "Draw a 5-4-3-2-1 diamond dot Chukkala Muggu."
    state = ProjectState(raw_requirement=prompt)
    state = RequirementAnalyzerAgent().run(state)
    assert state.rangoli_design is not None
    assert state.rangoli_design["dot_arrangement"] == "diamond"
    assert state.rangoli_design["dot_row_counts"] == [1, 2, 3, 4, 5, 4, 3, 2, 1]

    state = CodingAgent().run(state)
    state = TestingAgent().run(state)
    assert state.test_result is not None
    assert state.test_result.passed is True, state.test_result.stderr
    assert state.visual_png_path and os.path.isfile(state.visual_png_path)
    geom = (state.visual_validation or {}).get("muggu_geometry")
    assert geom is not None
    assert geom["dot_count"] == 25
    assert geom["path_count"] > 0


def test_floral_and_geometric_rangoli_preserved():
    for prompt, expected_motif in (
        ("Draw a lotus Rangoli with 12 symmetrical petals.", "lotus"),
        ("Create a geometric Rangoli with 8-fold rotational symmetry.", "geometric"),
        ("Generate a peacock Rangoli with detailed feathers.", "peacock"),
    ):
        spec = parse_rangoli_constraints(prompt)
        assert spec["primary_motif"] == expected_motif
        assert spec["is_chukkala_muggu"] is False
