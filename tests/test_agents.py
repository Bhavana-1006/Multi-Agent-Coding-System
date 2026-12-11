import pytest
from unittest.mock import MagicMock, patch
from Agents.retrieval_agent import RetrievalAgent
from Agents.review_agent import ReviewAgent, analyze_code_statically
from Agents.requirement_analyzer import RequirementAnalyzerAgent
from llm.client import LLMClient, RateLimitQuotaError
from schemas.state import ProjectState, RequirementSpec, ReviewResult, TestExecutionResult

def test_retrieval_agent():
    agent = RetrievalAgent()
    state = ProjectState(raw_requirement="Find palindrome in a string using algorithms")
    updated_state = agent.run(state)
    assert updated_state.retrieved_context is not None
    assert len(updated_state.retrieved_context) > 0
    assert "RetrievalAgent" in updated_state.action_history


def test_review_agent_syntax_error_short_circuit():
    agent = ReviewAgent()
    state = ProjectState(
        raw_requirement="Add two numbers",
        code="def add(a, b)\n    return a + b"
    )
    with patch("Agents.review_agent.generate_json") as mock_llm:
        updated_state = agent.run(state)
        mock_llm.assert_not_called()

    assert updated_state.review_feedback is not None
    assert updated_state.review_feedback.quality_score == 0.0
    assert updated_state.review_feedback.passed_review is False
    assert any("SyntaxError" in issue for issue in updated_state.review_feedback.issues)
    assert "ReviewAgent" in updated_state.action_history


def test_analyze_code_statically_metrics():
    clean_code = '''
def add(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b
'''
    clean_report = analyze_code_statically(clean_code)
    assert clean_report.syntax_error is None
    assert clean_report.function_count == 1
    assert clean_report.docstring_coverage == 1.0
    assert clean_report.max_complexity == 1
    assert clean_report.undefined_names == []
    assert clean_report.static_score == 1.0

    buggy_code = '''
def bad(x=[]):
    if x:
        return unknown_var
    return 0
'''
    buggy_report = analyze_code_statically(buggy_code)
    assert "unknown_var" in buggy_report.undefined_names
    assert buggy_report.critical_error is True
    assert buggy_report.docstring_coverage == 0.0
    assert buggy_report.static_score < 0.7


def test_review_agent_anchors_quality_score_with_static_analysis():
    agent = ReviewAgent()
    state = ProjectState(
        raw_requirement="Return sum of a and b",
        code="def f():\n    return missing_name\n"
    )
    mock_review = ReviewResult(
        quality_score=0.95,
        passed_review=True,
        issues=[],
        suggestions=[]
    )
    with patch("Agents.review_agent.generate_json", return_value=mock_review):
        updated_state = agent.run(state)

    fb = updated_state.review_feedback
    assert fb is not None
    assert fb.quality_score <= 0.5
    assert fb.passed_review is False
    assert any("missing_name" in issue for issue in fb.issues)


def test_requirement_analyzer_deterministic_humaneval():
    humaneval_prompt = '''from typing import List

def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold. Must run in O(n log n) time for non-negative threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([], 0.3)
    False
    """
'''
    agent = RequirementAnalyzerAgent()
    state = ProjectState(raw_requirement=humaneval_prompt)
    with patch("Agents.requirement_analyzer.generate_json") as mock_llm:
        updated = agent.run(state)
        mock_llm.assert_not_called()

    spec = updated.structured_requirement
    assert spec is not None
    assert "numbers: List[float]" in spec.inputs
    assert "threshold: float" in spec.inputs
    assert spec.outputs == ["return: bool"]
    assert spec.target_language == "python"
    assert len(spec.constraints) >= 1
    assert any("Doctest:" in ec for ec in spec.edge_cases)
    assert "RequirementAnalyzer" in updated.action_history


def test_requirement_analyzer_unstructured_falls_back_to_llm():
    agent = RequirementAnalyzerAgent()
    state = ProjectState(raw_requirement="Build a CLI tool that sorts CSV rows by date.")
    mock_spec = RequirementSpec(
        summary="Sort CSV rows by date via CLI.",
        inputs=["csv_file: str"],
        outputs=["sorted_csv: str"],
        target_language="python",
    )
    with patch("Agents.requirement_analyzer.generate_json", return_value=mock_spec) as mock_llm:
        updated = agent.run(state)
        mock_llm.assert_called_once()

    assert updated.structured_requirement == mock_spec


def test_generate_json_retries_and_raises_on_failure():
    llm = LLMClient.__new__(LLMClient)

    # Succeeds on retry
    with patch.object(llm, "generate", side_effect=["not json", '{"summary": "ok", "inputs": [], "outputs": []}']) as mock_gen:
        res = llm.generate_json("test", RequirementSpec, max_retries=1)
        assert res.summary == "ok"
        assert mock_gen.call_count == 2

    # Raises ValueError after exhausting retries instead of returning empty schema
    with patch.object(llm, "generate", return_value="still not json"):
        with pytest.raises(ValueError, match="Failed to parse/validate JSON"):
            llm.generate_json("test", RequirementSpec, max_retries=1)


def test_llm_client_ollama_failover_and_synthetic_fallback():
    llm = LLMClient.__new__(LLMClient)
    llm.groq_client = None
    llm.gemini_client = None
    llm.openai_client = None
    llm.ollama_model = "qwen2.5-coder:7b"
    llm.total_tokens_used = 0
    llm.total_prompt_tokens = 0
    llm.total_completion_tokens = 0

    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content="def add(a, b): return a + b"))]
    mock_resp.usage = MagicMock(prompt_tokens=10, completion_tokens=8, total_tokens=18)

    llm.ollama_client = MagicMock()
    llm.ollama_client.chat.completions.create.return_value = mock_resp

    out = llm.generate("Write add(a, b)")
    assert "def add(a, b)" in out
    llm.ollama_client.chat.completions.create.assert_called_once()
    assert llm.ollama_client.chat.completions.create.call_args.kwargs["model"] == "qwen2.5-coder:7b"

    # When Ollama also fails/times out, falls back to synthetic stub
    llm.ollama_client.chat.completions.create.side_effect = ConnectionError("Ollama offline")
    fallback_out = llm.generate("Write add(a, b)")
    assert "def solution" in fallback_out


def test_llm_client_tpd_fail_fast_and_no_synthetic_fallback():
    llm = LLMClient.__new__(LLMClient)
    llm.groq_client = MagicMock()
    llm.groq_model = "qwen/qwen3.8-27b"
    llm.gemini_client = None
    llm.openai_client = None
    llm.ollama_client = None
    llm.allow_synthetic_fallback = False
    llm.total_tokens_used = 0
    llm.total_prompt_tokens = 0
    llm.total_completion_tokens = 0

    tpd_qwen = RuntimeError(
        "Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` "
        "on tokens per day (TPD): Limit 200000, Used 199800, Requested 800. Please try again in 4m32.5s.', "
        "'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
    )
    tpd_gpt = RuntimeError(
        "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` "
        "on tokens per day (TPD): Limit 200000, Used 199500, Requested 1500. Please try again in 5m10.0s.', "
        "'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
    )
    llm.groq_client.chat.completions.create.side_effect = [tpd_qwen, tpd_gpt]

    # First call tries primary once, switches to fallback once, then raises RateLimitQuotaError
    with pytest.raises(RateLimitQuotaError) as exc_info:
        llm.generate("Write add(a, b)")
    assert llm.groq_client.chat.completions.create.call_count == 2
    assert set(exc_info.value.exhausted_models) == {"qwen/qwen3.8-27b", "openai/gpt-oss-120b"}
    assert exc_info.value.retry_after_seconds == pytest.approx(310.0, rel=1e-3)

    # Second call in the same session makes zero API calls against exhausted models
    with pytest.raises(RateLimitQuotaError):
        llm.generate("Write add(a, b)")
    assert llm.groq_client.chat.completions.create.call_count == 2


def test_llm_client_otpm_retries_without_marking_tpd():
    llm = LLMClient.__new__(LLMClient)
    llm.groq_client = MagicMock()
    llm.groq_model = "qwen/qwen3.8-27b"
    llm.gemini_client = None
    llm.openai_client = None
    llm.ollama_client = None
    llm.allow_synthetic_fallback = False
    llm.total_tokens_used = 0
    llm.total_prompt_tokens = 0
    llm.total_completion_tokens = 0

    otpm_err = RuntimeError(
        "Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` "
        "on output tokens per minute (OTPM): Limit 1000, Used 950, Requested 500. Please try again in 0.01s.', "
        "'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
    )
    ok_resp = MagicMock()
    ok_resp.choices = [MagicMock(message=MagicMock(content="OK"))]
    ok_resp.usage = MagicMock(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    llm.groq_client.chat.completions.create.side_effect = [otpm_err, ok_resp]

    with patch("llm.client.time.sleep"):
        out = llm.generate("Say OK")
    assert out == "OK"
    assert not llm.is_model_tpd_exhausted("qwen/qwen3.8-27b")
    assert not llm.is_model_tpd_exhausted("openai/gpt-oss-120b")


def test_llm_client_strict_single_model_lock_never_switches():
    llm = LLMClient.__new__(LLMClient)
    llm.groq_client = MagicMock()
    llm.groq_model = "qwen/qwen3.8-27b"
    llm.gemini_client = MagicMock()
    llm.openai_client = MagicMock()
    llm.ollama_client = MagicMock()
    llm.allow_synthetic_fallback = False
    llm.total_tokens_used = 0
    llm.total_prompt_tokens = 0
    llm.total_completion_tokens = 0
    llm.lock_model("openai/gpt-oss-120b", log_calls=True)

    # Even if caller passes another model arg, locked_model overrides it
    ok_resp = MagicMock()
    ok_resp.choices = [MagicMock(message=MagicMock(content="LOCKED_OK"))]
    ok_resp.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    llm.groq_client.chat.completions.create.return_value = ok_resp

    out = llm.generate("Say OK", model="qwen/qwen3.8-27b")
    assert out == "LOCKED_OK"
    assert llm.groq_client.chat.completions.create.call_args.kwargs["model"] == "openai/gpt-oss-120b"

    # On TPD exhaustion, never falls back to Qwen, Gemini, OpenAI, or Ollama
    tpd_gpt = RuntimeError(
        "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` "
        "on tokens per day (TPD): Limit 200000, Used 199800, Requested 1000. Please try again in 3m0.0s.', "
        "'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
    )
    llm.groq_client.chat.completions.create.side_effect = [tpd_gpt]
    with pytest.raises(RateLimitQuotaError) as exc_info:
        llm.generate("Write code")
    assert exc_info.value.exhausted_models == ["openai/gpt-oss-120b"]
    llm.gemini_client.models.generate_content.assert_not_called()
    llm.openai_client.chat.completions.create.assert_not_called()
    llm.ollama_client.chat.completions.create.assert_not_called()


def test_llm_client_groq_timeout_and_bounded_retries_strict_lock(capsys):
    from llm.client import DEFAULT_GROQ_TIMEOUT_SECONDS

    llm = LLMClient.__new__(LLMClient)
    llm.groq_client = MagicMock()
    llm.groq_model = "qwen/qwen3.8-27b"
    llm.groq_timeout = DEFAULT_GROQ_TIMEOUT_SECONDS
    llm.gemini_client = MagicMock()
    llm.openai_client = MagicMock()
    llm.ollama_client = MagicMock()
    llm.allow_synthetic_fallback = False
    llm.total_tokens_used = 0
    llm.total_prompt_tokens = 0
    llm.total_completion_tokens = 0
    llm.lock_model("openai/gpt-oss-120b", log_calls=True)

    # 1. Transient timeout then success logs duration and passes timeout=90.0
    ok_resp = MagicMock()
    ok_resp.choices = [MagicMock(message=MagicMock(content="RECOVERED"))]
    ok_resp.usage = MagicMock(prompt_tokens=10, completion_tokens=4, total_tokens=14)
    llm.groq_client.chat.completions.create.side_effect = [
        TimeoutError("Read timed out"),
        ok_resp,
    ]

    with patch("llm.client.time.sleep"):
        out = llm.generate("Plan step", max_retries=2)

    assert out == "RECOVERED"
    assert llm.groq_client.chat.completions.create.call_count == 2
    for call in llm.groq_client.chat.completions.create.call_args_list:
        assert call.kwargs["model"] == "openai/gpt-oss-120b"
        assert call.kwargs["timeout"] == 90.0

    captured = capsys.readouterr().out
    assert "[Groq Timeout attempt 1/3 | model=openai/gpt-oss-120b" in captured
    assert "duration=" in captured

    # 2. Exhausting bounded retries on timeout raises TimeoutError without switching models/providers
    llm.groq_client.chat.completions.create.reset_mock()
    llm.groq_client.chat.completions.create.side_effect = TimeoutError("Request timed out")

    with patch("llm.client.time.sleep"):
        with pytest.raises(TimeoutError, match="timed out after 3 attempts"):
            llm.generate("Plan step", max_retries=2)

    assert llm.groq_client.chat.completions.create.call_count == 3
    llm.gemini_client.models.generate_content.assert_not_called()
    llm.openai_client.chat.completions.create.assert_not_called()
    llm.ollama_client.chat.completions.create.assert_not_called()

    # 3. Exhausting bounded retries on connection error raises ConnectionError without switching
    llm.groq_client.chat.completions.create.reset_mock()
    llm.groq_client.chat.completions.create.side_effect = ConnectionError("Connection reset by peer")

    with patch("llm.client.time.sleep"):
        with pytest.raises(ConnectionError, match="connection failed after 3 attempts"):
            llm.generate("Plan step", max_retries=2)

    assert llm.groq_client.chat.completions.create.call_count == 3
    llm.gemini_client.models.generate_content.assert_not_called()
    llm.openai_client.chat.completions.create.assert_not_called()
    llm.ollama_client.chat.completions.create.assert_not_called()


def test_evaluate_live_comparison_does_not_save_incomplete_task_on_timeout(tmp_path):
    import json
    from training.calculate_metrics import evaluate_live_comparison

    ckpt_path = tmp_path / "ckpt.json"
    problems = [
        {"id": "p1", "difficulty": "Easy", "requirement": "req 1", "test_code": "assert True"},
        {"id": "p2", "difficulty": "Easy", "requirement": "req 2", "test_code": "assert True"},
    ]

    ok_state = ProjectState(
        raw_requirement="req 1",
        step_count=4,
        test_result=TestExecutionResult(passed=True, passed_tests=1, total_tests=1),
        review_feedback=ReviewResult(quality_score=0.9, passed_review=True, issues=[], suggestions=[]),
        action_history=["RequirementAnalyzer", "PlanningAgent"],
    )

    with patch("training.calculate_metrics.DeterministicRouter") as mock_router_cls, \
         patch("training.calculate_metrics.cost_tracker") as mock_tracker, \
         patch("training.calculate_metrics.llm_client") as mock_llm:
        mock_llm.allow_synthetic_fallback = True
        mock_llm.locked_model = None
        mock_llm.log_model_calls = False
        mock_tracker.get_episode_summary.return_value = {
            "llm_calls_count": 1,
            "total_tokens": 100,
            "call_history": [{"model": "openai/gpt-oss-120b", "prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100}],
        }
        mock_router = mock_router_cls.return_value
        mock_router.run.side_effect = [ok_state, TimeoutError("Groq request timed out")]

        with pytest.raises(TimeoutError):
            evaluate_live_comparison(
                problems,
                model_path="nonexistent.zip",
                checkpoint_path=str(ckpt_path),
                locked_model="openai/gpt-oss-120b",
            )

    saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert [r["id"] for r in saved["baseline_records"]] == ["p1"]
    assert saved["rl_records"] == []


def test_coding_agent_does_not_execute_tests_or_mutate_test_result():
    from Agents.coding_agent import CodingAgent

    agent = CodingAgent(n_candidates=3)
    state = ProjectState(
        raw_requirement="Write add(a, b)",
        test_code="assert add(1, 2) == 3",
    )

    with patch("Agents.coding_agent.generate", return_value="```python\ndef add(a, b):\n    return a + b\n```") as mock_gen:
        updated = agent.run(state)

    assert mock_gen.call_count == 1
    assert "def add(a, b):" in updated.code
    assert updated.test_result is None
    assert "CodingAgent" in updated.action_history


def test_coding_agent_skips_syntax_error_candidate():
    from Agents.coding_agent import CodingAgent

    agent = CodingAgent(n_candidates=3)
    state = ProjectState(raw_requirement="Write add(a, b)")

    bad_cand = "```python\ndef add(a, b)\n    return a + b\n```"
    good_cand = "```python\ndef add(a, b):\n    return a + b\n```"
    with patch("Agents.coding_agent.generate", side_effect=[bad_cand, good_cand]) as mock_gen:
        updated = agent.run(state)

    assert mock_gen.call_count == 2
    assert "def add(a, b):" in updated.code
    assert updated.test_result is None


def test_self_repair_preserves_best_code_on_all_syntax_errors():
    from Agents.self_repair_agent import SelfRepairAgent

    agent = SelfRepairAgent(n_candidates=2)
    original_code = "def add(a, b):\n    return a - b"
    initial_result = TestExecutionResult(passed=False, total_tests=2, passed_tests=1, failed_tests=1, stderr="AssertionError")
    state = ProjectState(
        raw_requirement="Write add(a, b)",
        code=original_code,
        best_code=original_code,
        best_pass_ratio=0.5,
        test_result=initial_result,
    )

    with patch("Agents.self_repair_agent.generate", return_value="```python\ndef add(a, b)\n    return a + b\n```") as mock_gen:
        updated = agent.run(state)

    assert mock_gen.call_count == 2
    assert updated.code == original_code
    assert updated.test_result is initial_result
    assert len(updated.repair_history) == 2
    assert all("SyntaxError" in entry for entry in updated.repair_history)


def test_self_repair_uses_best_code_on_regression_and_accepts_valid_candidate():
    from Agents.self_repair_agent import SelfRepairAgent

    agent = SelfRepairAgent(n_candidates=3)
    best_code = "def add(a, b):\n    return a + b if a > 0 else 0"
    regressed_code = "def add(a, b):\n    return 0"
    state = ProjectState(
        raw_requirement="Write add(a, b)",
        code=regressed_code,
        best_code=best_code,
        best_pass_ratio=0.75,
        test_result=TestExecutionResult(passed=False, total_tests=4, passed_tests=1, failed_tests=3),
    )

    bad_cand = "```python\ndef add(a, b)\n    return a + b\n```"
    good_cand = "```python\ndef add(a, b):\n    return a + b\n```"
    with patch("Agents.self_repair_agent.generate", side_effect=[bad_cand, good_cand]) as mock_gen:
        updated = agent.run(state)

    assert mock_gen.call_count == 2
    sent_prompt = mock_gen.call_args_list[0].kwargs["prompt"]
    assert best_code in sent_prompt
    assert updated.code == "def add(a, b):\n    return a + b"
    assert updated.test_result is None


def test_testing_agent_tracks_best_code_and_error_analysis_sees_repair_history():
    from Agents.testing_agent import TestingAgent
    from Agents.error_analysis_agent import ErrorAnalysisAgent

    tester = TestingAgent()
    better_code = "def add(a, b):\n    return a + b if a >= 0 else 0"
    worse_code = "def add(a, b):\n    return 0"
    state = ProjectState(
        raw_requirement="Write add(a, b)",
        code=better_code,
        test_code="assert add(1, 2) == 3\nassert add(-1, 2) == 1",
    )

    # First run: 1/2 passed -> recorded as best_code
    state = tester.run(state)
    assert state.best_code == better_code
    assert state.best_pass_ratio == 0.5

    # Simulate a regressed repair followed by TestingAgent
    state.code = worse_code
    state.repair_attempt_count = 1
    state.action_history.append("SelfRepairAgent")
    state = tester.run(state)

    assert state.best_code == better_code
    assert state.best_pass_ratio == 0.5
    assert len(state.repair_history) == 1
    assert "0/2 passed" in state.repair_history[0]

    analyzer = ErrorAnalysisAgent()
    with patch("Agents.error_analysis_agent.generate", return_value="Root cause: returns 0") as mock_gen:
        state = analyzer.run(state)

    sent_prompt = mock_gen.call_args.kwargs["prompt"]
    assert "Prior Failed Repair Attempts" in sent_prompt
    assert "0/2 passed" in sent_prompt
