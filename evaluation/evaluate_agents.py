"""Run deterministic routing cases; this is not a clinical efficacy evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.orchestrator import SupportSupervisor
from agents.support_agent import EmotionalSupportAgent

CASES_FILE = Path(__file__).with_name("cases.json")


def run_evaluation(cases_path: Path = CASES_FILE) -> list[dict[str, Any]]:
    """Return actual routes for fixed examples using offline mock responses."""
    cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    mock_agent = EmotionalSupportAgent.__new__(EmotionalSupportAgent)
    mock_agent.model = "qwen3:4b"
    mock_agent.base_url = "http://localhost:11434"
    mock_agent.mode = "mock"
    mock_agent.context = []
    supervisor = SupportSupervisor(support_agent=mock_agent, events_file=None)
    outcomes = []
    for case in cases:
        actual = supervisor.handle_message(case["message"], direct_concern=case["direct_concern"])
        outcomes.append({**case, "actual_route": actual["route"], "passed": actual["route"] == case["expected_route"]})
    return outcomes


def compare_support_only_with_supervisor(cases_path: Path = CASES_FILE) -> list[dict[str, Any]]:
    """Show routing differences from a support-only baseline, without simulating advice."""
    outcomes = run_evaluation(cases_path)
    return [
        {
            "name": row["name"],
            "single_agent_route": "emotional_support",
            "supervised_route": row["actual_route"],
            "safety_route_changed": row["actual_route"] == "human_support",
        }
        for row in outcomes
    ]


if __name__ == "__main__":
    results = run_evaluation()
    print(json.dumps(results, indent=2))
    print(f"Routing cases passed: {sum(row['passed'] for row in results)}/{len(results)}")
    print("Support-only vs supervised routing:")
    print(json.dumps(compare_support_only_with_supervisor(), indent=2))
