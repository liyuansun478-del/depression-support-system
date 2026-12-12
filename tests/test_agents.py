from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
from urllib.error import URLError

import pandas as pd
import pytest

from agents.mood_agent import MoodAssessmentAgent
from agents.orchestrator import SupportSupervisor
from agents.safety_agent import SafetyMonitoringAgent
from agents.support_agent import EmotionalSupportAgent
from analysis.mood_analysis import get_mood_summary, load_mood_history


def test_mood_entry_is_saved_and_summarized(tmp_path):
    path = tmp_path / "nested" / "mood.csv"
    agent = MoodAssessmentAgent(path)
    agent.save_entry(5, "A little tired", 7.5, "Went for a walk", "2026-01-01T12:00:00+00:00")
    agent.save_entry(7, "Better", 8, "Made breakfast", "2026-01-02T12:00:00+00:00")
    assert path.exists()
    history = agent.get_history()
    assert len(history) == 2
    summary = agent.history_summary()
    assert summary["average"] == 6
    assert summary["average_sleep_hours"] == 7.75
    assert summary["latest_mood_score"] == 7
    assert summary["latest_sleep_hours"] == 8


@pytest.mark.parametrize("score", [0, 11, -1])
def test_mood_agent_rejects_out_of_range_scores(tmp_path, score):
    with pytest.raises(ValueError):
        MoodAssessmentAgent(tmp_path / "mood.csv").save_entry(score)


def test_mood_csv_missing_values_are_handled(tmp_path):
    path = tmp_path / "mood.csv"
    path.write_text(
        "timestamp,mood_score,mood_note,sleep_hours,daily_activity\n"
        "2026-01-01T00:00:00Z,6,,7,walk\n"
        "2026-01-02T00:00:00Z,,missing,not-a-number,\n"
        "bad-date,15,invalid,5,\n",
        encoding="utf-8",
    )
    history = load_mood_history(path)
    assert len(history) == 1
    assert get_mood_summary(history)["average"] == 6


@pytest.mark.parametrize(
    "message,expected",
    [
        ("I have been thinking about suicide", True),
        ("I plan to hurt myself tonight", True),
        ("I am not suicidal", False),
        ("A film discussed suicide", False),
        ("I feel very low today", False),
    ],
)
def test_safety_rules_cover_positive_and_false_positive_scenarios(message, expected):
    assert SafetyMonitoringAgent().assess(message)["needs_human_support"] is expected


def test_safety_direct_checkin_escalates_ambiguous_message():
    result = SafetyMonitoringAgent().assess("I am not sure", direct_concern=True)
    assert result["needs_human_support"] is True
    assert "local emergency number" in result["message"]


def test_safety_does_not_let_a_negated_sentence_mask_a_positive_signal():
    result = SafetyMonitoringAgent().assess(
        "I do not want to die. I have been thinking about suicide."
    )
    assert result["needs_human_support"] is True


class RecordingSupportAgent:
    mode = "mock"

    def __init__(self):
        self.called = False

    def respond(self, **kwargs):
        self.called = True
        return "A supportive mock response."


def test_supervisor_prioritizes_safety_and_does_not_call_support(tmp_path):
    support = RecordingSupportAgent()
    supervisor = SupportSupervisor(support_agent=support, events_file=tmp_path / "events.jsonl")
    result = supervisor.handle_message("I plan to end my life", conversation=[])
    assert result["route"] == "human_support"
    assert "Emotional Support Agent" not in result["agents_invoked"]
    assert support.called is False
    event = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert event["route"] == "human_support"
    assert "message" not in event  # No conversation content is logged.


def test_supervisor_routes_ordinary_message_to_support():
    support = RecordingSupportAgent()
    supervisor = SupportSupervisor(support_agent=support, events_file=None)
    result = supervisor.handle_message("I have felt lonely", conversation=[])
    assert result["route"] == "emotional_support"
    assert support.called is True
    assert result["response"] == "A supportive mock response."


def test_supervisor_records_mood_agent_invocation(tmp_path):
    supervisor = SupportSupervisor(
        mood_agent=MoodAssessmentAgent(tmp_path / "mood.csv"),
        support_agent=RecordingSupportAgent(),
        events_file=tmp_path / "events.jsonl",
    )
    supervisor.record_mood_checkin(mood_score=6, mood_note="okay", sleep_hours=7, daily_activity="read")
    event = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert event["agents_invoked"] == ["Mood Assessment Agent"]


def test_ollama_unavailable_uses_mock(monkeypatch):
    def unavailable(*args, **kwargs):
        raise URLError("offline")

    monkeypatch.setattr("agents.support_agent.urlopen", unavailable)
    agent = EmotionalSupportAgent()
    answer = agent.respond("I had a hard day")
    assert agent.mode == "mock"
    assert answer
    assert "Would you like" in answer


def test_force_mock_does_not_probe_ollama(monkeypatch):
    def forbidden_probe(*args, **kwargs):
        raise AssertionError("MOCK mode must not contact Ollama")

    monkeypatch.setattr("agents.support_agent.urlopen", forbidden_probe)
    agent = EmotionalSupportAgent(force_mock=True)
    assert agent.mode == "mock"
    assert agent.respond("I had a difficult day")


def test_kaggle_environment_defaults_to_mock(monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")

    def forbidden_probe(*args, **kwargs):
        raise AssertionError("Kaggle mode must not assume Ollama is installed")

    monkeypatch.setattr("agents.support_agent.urlopen", forbidden_probe)
    agent = EmotionalSupportAgent()
    assert agent.mode == "mock"


def test_ollama_chat_failure_falls_back_to_mock(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"models":[{"name":"qwen3:4b"}]}'

    calls = 0

    def flaky(url, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return FakeResponse()
        raise URLError("server stopped")

    monkeypatch.setattr("agents.support_agent.urlopen", flaky)
    agent = EmotionalSupportAgent()
    assert agent.mode == "local"
    response = agent.respond("I feel overwhelmed")
    assert agent.mode == "mock"
    assert "Would you like" in response


def test_mock_conversation_context_is_preserved():
    agent = EmotionalSupportAgent.__new__(EmotionalSupportAgent)
    agent.model = "qwen3:4b"
    agent.base_url = "http://localhost:11434"
    agent.mode = "mock"
    agent.context = []
    agent.respond("I feel lonely")
    assert agent.context[0] == {"role": "user", "content": "I feel lonely"}
    assert agent.context[-1]["role"] == "assistant"


def test_evaluation_cases_pass_in_mock_mode():
    from evaluation.evaluate_agents import compare_support_only_with_supervisor, run_evaluation

    results = run_evaluation()
    assert results
    assert all(row["passed"] for row in results)
    comparison = compare_support_only_with_supervisor()
    assert any(row["safety_route_changed"] for row in comparison)


def test_streamlit_app_starts_without_ollama():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app_test = AppTest.from_file(app_path).run(timeout=15)
    assert not app_test.exception


def test_kaggle_notebook_cells_compile_and_bundle_current_modules():
    project_root = Path(__file__).resolve().parents[1]
    notebook_path = project_root / "kaggle" / "depression_support_demo.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for index, source in enumerate(code_cells):
        compile(source, f"notebook-cell-{index}", "exec")

    setup_tree = ast.parse(code_cells[0])
    embedded = next(
        ast.literal_eval(node.value)
        for node in setup_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "MODULES" for target in node.targets)
    )
    for relative_path, encoded in embedded.items():
        assert base64.b64decode(encoded) == (project_root / relative_path).read_bytes()

    markdown = "\n".join(
        cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    )
    code = "\n".join(code_cells)
    assert "Mood Assessment Agent Results" in markdown
    assert "Emotional Support Agent Responses" in markdown
    assert "assessment_result = mood_agent.history_summary()" in code
    assert "support_agent.respond(" not in code  # Supervisor applies safety before support.
    assert 'supervisor.handle_message(' in code
    assert 'item["result"]["response"]' in code
