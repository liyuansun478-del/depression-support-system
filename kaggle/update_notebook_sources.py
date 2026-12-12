"""Refresh the self-contained Kaggle notebook's snapshot of project modules."""

from __future__ import annotations

import ast
import base64
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = Path(__file__).with_name("depression_support_demo.ipynb")
MODULE_PATHS = (
    "agents/__init__.py",
    "agents/mood_agent.py",
    "agents/support_agent.py",
    "agents/safety_agent.py",
    "agents/orchestrator.py",
    "analysis/__init__.py",
    "analysis/mood_analysis.py",
)


def update_notebook_sources() -> None:
    """Replace the embedded module map with current repository Python files."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    setup_cell = next(
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "MODULES = " in cell["source"]
    )
    module_map = {
        path: base64.b64encode((PROJECT_ROOT / path).read_bytes()).decode("ascii")
        for path in MODULE_PATHS
    }
    source_lines = setup_cell["source"].splitlines()
    syntax_tree = ast.parse(setup_cell["source"])
    module_assignment = next(
        node
        for node in syntax_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "MODULES" for target in node.targets)
    )
    source_lines[module_assignment.lineno - 1] = f"MODULES = {module_map!r}"
    setup_cell["source"] = "\n".join(source_lines)
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Updated module snapshot in {NOTEBOOK_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    update_notebook_sources()
