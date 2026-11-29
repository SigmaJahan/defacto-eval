"""Tabular exports for audit reports.

``findings_table`` flattens a report into one row per finding, which feeds the
CSV writer and the optional pandas DataFrame.
"""

from __future__ import annotations

import csv
from typing import Any


def findings_table(report: dict) -> list:
    """Flatten a report's findings into one dict per finding."""
    rows = []
    for f in report.get("findings", []):
        row: dict[str, Any] = {
            "id": f.get("type"),
            "severity": f.get("severity"),
            "title": f.get("title"),
            "summary": f.get("summary", ""),
        }
        for key, value in (f.get("metrics") or {}).items():
            row[f"metric_{key}"] = value
        rows.append(row)
    return rows


def to_dataframe(report: dict):
    """Return a pandas DataFrame of the report's findings (pandas optional)."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            'pandas is required for DataFrame export; install with `pip install "defacto-eval[pandas]"`'
        ) from exc
    return pd.DataFrame(findings_table(report))


def to_csv(report: dict, path: str) -> str:
    """Write the report's findings to CSV using only the standard library."""
    rows = findings_table(report)
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write("")
        return path
    fieldnames = sorted({k for r in rows for k in r})
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
