"""Collect, validate, and summarize self-reported mood check-ins."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "mood_history.csv"
CSV_COLUMNS = ["timestamp", "mood_score", "mood_note", "sleep_hours", "daily_activity", "source"]


class MoodAssessmentAgent:
    """Handles user-reported mood data; scores are not clinical measures."""

    def __init__(self, data_file: Path = DATA_FILE) -> None:
        self.data_file = Path(data_file)

    def save_entry(
        self,
        mood_score: int,
        mood_note: str = "",
        sleep_hours: float | None = None,
        daily_activity: str = "",
        timestamp: str | None = None,
        source: str = "user",
    ) -> dict[str, Any]:
        """Validate and append one user check-in to CSV."""
        score = int(mood_score)
        sleep = None if sleep_hours is None else float(sleep_hours)
        if not 1 <= score <= 10:
            raise ValueError("Mood score must be from 1 to 10.")
        if sleep is not None and not 0 <= sleep <= 24:
            raise ValueError("Sleep hours must be from 0 to 24.")
        if source not in {"user", "synthetic"}:
            raise ValueError("Source must be 'user' or 'synthetic'.")
        entry = {
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mood_score": score,
            "mood_note": str(mood_note).strip(),
            "sleep_hours": sleep,
            "daily_activity": str(daily_activity).strip(),
            "source": source,
        }
        self.data_file.parent.mkdir(parents=True, exist_ok=True)
        row = pd.DataFrame([entry], columns=CSV_COLUMNS)
        # Preserve older CSVs while adding newly introduced columns.
        if self.data_file.exists() and self.data_file.stat().st_size > 0:
            old = pd.read_csv(self.data_file)
            old = old.reindex(columns=CSV_COLUMNS)
            row = pd.concat([old, row], ignore_index=True)
        row.to_csv(self.data_file, index=False)
        return entry

    def get_history(self) -> pd.DataFrame:
        """Return records with valid scores, tolerating missing or malformed rows."""
        if not self.data_file.exists() or self.data_file.stat().st_size == 0:
            return pd.DataFrame(columns=CSV_COLUMNS)
        frame = pd.read_csv(self.data_file)
        for column in CSV_COLUMNS:
            if column not in frame:
                frame[column] = pd.NA
        frame["mood_score"] = pd.to_numeric(frame["mood_score"], errors="coerce")
        frame["sleep_hours"] = pd.to_numeric(frame["sleep_hours"], errors="coerce")
        frame = frame.dropna(subset=["mood_score"])
        frame = frame[frame["mood_score"].between(1, 10)]
        if "timestamp" in frame:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
            frame = frame.sort_values("timestamp", na_position="last")
        return frame.reset_index(drop=True)

    def history_summary(self) -> dict[str, Any]:
        """Summarize self-reported mood and sleep without clinical interpretation."""
        frame = self.get_history()
        if frame.empty:
            return {
                "count": 0,
                "average": None,
                "minimum": None,
                "maximum": None,
                "trend": "not enough entries",
                "sleep_count": 0,
                "average_sleep_hours": None,
                "latest_mood_score": None,
                "latest_sleep_hours": None,
            }
        scores = frame["mood_score"]
        trend = "not enough entries"
        if len(scores) >= 2:
            change = float(scores.iloc[-1] - scores.iloc[0])
            trend = "higher" if change > 0 else "lower" if change < 0 else "unchanged"
        sleep_values = pd.to_numeric(frame["sleep_hours"], errors="coerce").dropna()
        latest = frame.iloc[-1]
        return {
            "count": int(scores.count()),
            "average": float(scores.mean()),
            "minimum": float(scores.min()),
            "maximum": float(scores.max()),
            "trend": trend,
            "sleep_count": int(sleep_values.count()),
            "average_sleep_hours": (
                float(sleep_values.mean()) if not sleep_values.empty else None
            ),
            "latest_mood_score": float(latest["mood_score"]),
            "latest_sleep_hours": (
                float(latest["sleep_hours"])
                if pd.notna(latest["sleep_hours"])
                else None
            ),
        }
