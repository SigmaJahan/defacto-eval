"""Loading helpers shared by the CLI and library users."""

from __future__ import annotations

import json
from typing import Any


def load(path: str) -> Any:
    """Load a JSON file, or a newline-delimited text file when JSON parsing fails."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [line.rstrip("\n") for line in text.splitlines() if line.strip()]


def load_numbers(path: str) -> list:
    return [float(v) for v in load(path)]


def load_records(path: str) -> list:
    """Load a list of record dicts, or a dict-of-columns, into a list of dicts."""
    data = load(path)
    if isinstance(data, list):
        return [dict(r) if isinstance(r, dict) else {"value": r} for r in data]
    if isinstance(data, dict):
        keys = list(data.keys())
        if not keys:
            return []
        n = len(data[keys[0]])
        return [{k: data[k][i] for k in keys} for i in range(n)]
    raise ValueError(f"expected a JSON list or dict of columns, got {type(data).__name__}")
