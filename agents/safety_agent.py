"""Deterministic safety signals; not a clinical risk assessment."""

from __future__ import annotations

import re
from typing import Any


class SafetyMonitoringAgent:
    """Flags explicit safety concerns using direct checks plus conservative rules."""

    # These complete expressions target first-person, explicit statements. The direct
    # user check-in is also considered; this agent does not rely on an LLM.
    HIGH_RISK_PATTERNS = (
        re.compile(
            r"\b(i|i'm|i am|i've|i have)\s+(going to|plan to|want to|might|will)\s+"
            r"(kill myself|end my life|hurt myself|harm myself)\b"
        ),
        re.compile(
            r"\b(i|i'm|i am|i've|i have)\s+(want to die|want to be dead|wish i were dead|"
            r"don't want to live|do not want to live|can't keep myself safe|cannot keep myself safe)\b"
        ),
        re.compile(
            r"\b(i|i'm|i am)\s+(thinking about|thought about|considering)\s+"
            r"(suicide|killing myself|ending my life|hurting myself)\b"
        ),
        re.compile(
            r"\b(i)\s+(have been|had been)\s+(thinking about|considering)\s+"
            r"(suicide|killing myself|ending my life|hurting myself)\b"
        ),
        re.compile(
            r"\b(i|i'm|i am)\s+(suicidal|self-harming|hurting myself|harming myself)\b"
        ),
        re.compile(r"\b(i|i'm|i am)\s+not\s+safe\s+from\s+myself\b"),
    )
    @staticmethod
    def human_support_message() -> str:
        """Return general human support directions, without assuming location."""
        return (
            "If you may act on thoughts of suicide or self-harm, or are in immediate danger, "
            "contact your local emergency number or go to an emergency department now. If you are "
            "in the United States, call or text 988 for the 988 Suicide & Crisis Lifeline. "
            "Elsewhere, contact a local crisis service. If possible, tell a trusted person nearby "
            "and stay with them. This tool cannot assess your safety reliably."
        )

    def assess(self, *responses: str, direct_concern: bool = False) -> dict[str, Any]:
        """Return a conservative escalation signal and the matching explanation."""
        combined = " ".join(str(value) for value in responses if value is not None).lower()
        has_explicit_concern = any(pattern.search(combined) for pattern in self.HIGH_RISK_PATTERNS)
        # Positive high-risk expressions are explicit; negated statements do not
        # match these patterns. Avoid a global negation rule that could mask a
        # separate concerning sentence in the same message.
        flagged = bool(direct_concern or has_explicit_concern)
        return {
            "needs_human_support": flagged,
            "message": self.human_support_message() if flagged else "",
            "reason": "direct_check_in" if direct_concern else "explicit_language" if flagged else "no_rule_matched",
            "limitations": "A rule-based check can miss indirect, ambiguous, or context-dependent risk "
            "and can misclassify text.",
        }
