"""Lightweight supervisor that routes safety before emotional support."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.mood_agent import MoodAssessmentAgent
from agents.safety_agent import SafetyMonitoringAgent
from agents.support_agent import EmotionalSupportAgent

EVENTS_FILE = Path(__file__).resolve().parents[1] / "data" / "agent_events.jsonl"


class SupportSupervisor:
    """Coordinate the three agents and keep safety escalation higher priority."""

    def __init__(
        self,
        mood_agent: MoodAssessmentAgent | None = None,
        safety_agent: SafetyMonitoringAgent | None = None,
        support_agent: EmotionalSupportAgent | None = None,
        events_file: Path | None = EVENTS_FILE,
    ) -> None:
        self.mood_agent = mood_agent or MoodAssessmentAgent()
        self.safety_agent = safety_agent or SafetyMonitoringAgent()
        self.support_agent = support_agent or EmotionalSupportAgent()
        self.events_file = Path(events_file) if events_file else None

    def handle_message(
        self,
        message: str,
        conversation: list[dict[str, str]] | None = None,
        direct_concern: bool = False,
        mood_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Check safety first; ordinary support is generated only if not escalated."""
        safety = self.safety_agent.assess(message, direct_concern=direct_concern)
        agents_invoked = ["Safety Monitoring Agent"]
        if safety["needs_human_support"]:
            response = safety["message"]
            route = "human_support"
            reason = safety["reason"]
        else:
            response = self.support_agent.respond(
                message=message,
                mood_context=mood_context,
                conversation=conversation,
            )
            route = "emotional_support"
            reason = "no_safety_rule_matched"
            agents_invoked.append("Emotional Support Agent")
        result = {
            "response": response,
            "route": route,
            "reason": reason,
            "safety": safety,
            "agents_invoked": agents_invoked,
            "mode": self.support_agent.mode,
        }
        self._log_event(result)
        return result

    def record_mood_checkin(self, **mood_values: Any) -> dict[str, Any]:
        """Save a check-in through the mood agent and record its invocation."""
        entry = self.mood_agent.save_entry(**mood_values)
        self._log_event(
            {
                "agents_invoked": ["Mood Assessment Agent"],
                "route": "mood_check_in",
                "reason": "user_submitted_check_in",
                "mode": self.support_agent.mode,
            }
        )
        return entry

    def _log_event(self, result: dict[str, Any]) -> None:
        """Record routing metadata without logging conversation content."""
        if self.events_file is None:
            return
        self.events_file.parent.mkdir(parents=True, exist_ok=True)
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "agents_invoked": result["agents_invoked"],
            "route": result["route"],
            "reason": result["reason"],
            "mode": result["mode"],
        }
        with self.events_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")
