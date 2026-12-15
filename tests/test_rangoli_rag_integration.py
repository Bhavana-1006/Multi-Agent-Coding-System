"""Phase 4 integration tests for Rangoli RAG retrieval, blueprint-guided synthesis, and safe fallbacks."""

from unittest.mock import patch

from Agents.coding_agent import CodingAgent
from Agents.requirement_analyzer import RequirementAnalyzerAgent
from Agents.retrieval_agent import RetrievalAgent
from Agents.self_repair_agent import SelfRepairAgent
from Agents.testing_agent import TestingAgent
from schemas.state import ProjectState


def test_retrieval_agent_routes_rangoli_to_rangoli_store():
    state = ProjectState(raw_requirement="Draw a sikku kolam on a 5x5 diamond grid")
    state = RequirementAnalyzerAgent().run(state)
    state = RetrievalAgent().run(state)

    assert state.retrieved_context is not None
    assert "Retrieved Rangoli Reference Blueprints" in state.retrieved_context
    assert "sikku_kambi_kolam" in state.retrieved_context
    assert "sikku_" in state.retrieved_context


def test_retrieval_agent_keeps_coding_prompts_on_kb():
    state = ProjectState(raw_requirement="Write a python function is_palindrome(s: str) -> bool")
    state = RetrievalAgent().run(state)

    assert state.retrieved_context is not None
    assert "Retrieved Reference Patterns" in state.retrieved_context
    assert "Retrieved Rangoli Reference Blueprints" not in state.retrieved_context


def test_coding_agent_uses_blueprint_guided_llm_when_available():
    fake_llm_code = """```python
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def draw_custom_floral():
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.0, facecolor="#FF4D8D", edgecolor="#FFD166"))
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    plt.show()

if __name__ == "__main__":
    draw_custom_floral()
```"""
    state = ProjectState(
        raw_requirement="Draw a floral lotus rangoli with 12 petals",
        retrieved_context="### Retrieved Rangoli Reference Blueprints\n[1] Blueprint floral_001\nCategory: floral_rangoli",
    )
    with patch("Agents.coding_agent.generate", return_value=fake_llm_code) as mock_gen:
        state = CodingAgent().run(state)
        assert mock_gen.called
        assert "draw_custom_floral" in state.code

    state = TestingAgent().run(state)
    assert state.test_result is not None
    assert state.test_result.passed is True
    assert state.visual_svg is not None and "<svg" in state.visual_svg


def test_coding_agent_falls_back_on_llm_failure():
    state = ProjectState(
        raw_requirement="Draw a geometric symmetrical star rangoli with 8-fold symmetry",
        retrieved_context="### Retrieved Rangoli Reference Blueprints\n[1] Blueprint geo_001\nCategory: geometric_symmetrical",
    )
    with patch("Agents.coding_agent.generate", side_effect=RuntimeError("offline")):
        state = CodingAgent().run(state)

    assert "draw_geometric_rangoli" in state.code
    state = TestingAgent().run(state)
    assert state.test_result.passed is True
    assert state.visual_svg is not None and "<svg" in state.visual_svg


def test_coding_agent_rejects_non_visual_llm_and_falls_back():
    state = ProjectState(
        raw_requirement="Draw a dot-based muggu with 5x5 dots",
        retrieved_context="### Retrieved Rangoli Reference Blueprints\n[1] Blueprint muggu_001\nCategory: dot_based_muggu",
    )
    with patch("Agents.coding_agent.generate", return_value="```python\nprint('* * * * *')\n```"):
        state = CodingAgent().run(state)

    assert "matplotlib" in state.code
    assert "draw_rangoli" in state.code


def test_self_repair_falls_back_when_llm_unavailable():
    state = ProjectState(
        raw_requirement="Create a sikku kolam pattern",
        code="print('* * *')",
        retrieved_context="### Retrieved Rangoli Reference Blueprints\n[1] Blueprint sikku_001\nCategory: sikku_kambi_kolam",
    )
    state = TestingAgent().run(state)
    assert state.test_result.passed is False

    with patch("Agents.self_repair_agent.generate", side_effect=RuntimeError("offline")):
        state = SelfRepairAgent().run(state)

    assert "draw_sikku_kolam" in state.code
    state = TestingAgent().run(state)
    assert state.test_result.passed is True
    assert state.visual_svg is not None and "<svg" in state.visual_svg
