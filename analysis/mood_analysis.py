"""Pandas and Matplotlib helpers for descriptive mood history."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "mood_history.csv"
SAMPLE_FILE = PROJECT_ROOT / "data" / "sample_mood_history.csv"


def load_mood_history(path: Path = DATA_FILE) -> pd.DataFrame:
    """Load user CSV data and drop rows with missing or invalid mood scores."""
    columns = ["timestamp", "mood_score", "mood_note", "sleep_hours", "daily_activity", "source"]
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame(columns=columns)
    for column in columns:
        if column not in frame:
            frame[column] = pd.NA
    frame["mood_score"] = pd.to_numeric(frame["mood_score"], errors="coerce")
    frame["sleep_hours"] = pd.to_numeric(frame["sleep_hours"], errors="coerce")
    frame = frame.dropna(subset=["mood_score"])
    frame = frame[frame["mood_score"].between(1, 10)]
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    return frame.sort_values("timestamp", na_position="last").reset_index(drop=True)


def load_sample_history() -> pd.DataFrame:
    """Load only the explicitly fictional example dataset."""
    return load_mood_history(SAMPLE_FILE)


def get_mood_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Calculate basic descriptive statistics, not clinical interpretation."""
    scores = pd.to_numeric(frame.get("mood_score", pd.Series(dtype=float)), errors="coerce").dropna()
    if scores.empty:
        return {
            "count": 0,
            "average": None,
            "minimum": None,
            "maximum": None,
            "standard_deviation": None,
            "trend": "not enough entries",
        }
    values = scores.to_numpy(dtype=float)
    trend = "not enough entries"
    if len(values) > 1:
        delta = float(values[-1] - values[0])
        trend = "higher" if delta > 0 else "lower" if delta < 0 else "unchanged"
    return {
        "count": int(len(values)),
        "average": float(np.mean(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "trend": trend,
    }


def create_mood_figure(frame: pd.DataFrame) -> plt.Figure:
    """Create a mood-over-time line chart from self-reported records."""
    fig, axis = plt.subplots(figsize=(8, 3.5))
    chart_data = frame.dropna(subset=["mood_score"]).copy()
    axis.plot(chart_data["timestamp"], chart_data["mood_score"], marker="o", color="#3b7f75", linewidth=2)
    axis.set_ylim(1, 10)
    axis.set_xlabel("Date")
    axis.set_ylabel("Self-reported mood (1–10)")
    axis.set_title("Mood check-ins over time")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def save_mood_chart(frame: pd.DataFrame, output_path: Path) -> Path:
    """Save a chart image and return its path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = create_mood_figure(frame)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path
