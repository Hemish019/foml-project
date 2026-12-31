"""Shared experiment settings and project paths."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_plan():
    return json.loads((ROOT / "experiment_plan.json").read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
