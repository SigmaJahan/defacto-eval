"""Render an audit report to Markdown or JSON."""

from __future__ import annotations

import json
import math
from typing import Any


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v != v:  # NaN
            return "n/a"
        return f"{v:.4f}"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if v is None:
        return "n/a"
    return str(v)


def render_markdown(report: dict) -> str:
    meta = report.get("meta", {})
    lines: list[str] = ["# DeFacto Audit Report", ""]
    if meta:
        target = meta.get("target") or "n/a"
        lines.append(f"- **Target:** {target}")
        lines.append(f"- **Generated:** {meta.get('generated_at', 'n/a')}")
        lines.append(f"- **Tool:** defacto {meta.get('version', '?')}")
        lines.append("")
    findings = report.get("findings", [])
    if not findings:
        lines.append("_No findings._")
        return "\n".join(lines)
    lines.append(f"**Findings:** {len(findings)}")
    lines.append("")
    for i, f in enumerate(findings, 1):
        sev = str(f.get("severity", "info")).upper()
        lines.append(f"## {i}. [{sev}] {f.get('title', '')}")
        lines.append("")
        if f.get("summary"):
            lines.append(str(f["summary"]))
            lines.append("")
        metrics = f.get("metrics") or {}
        if metrics:
            lines.append("| Metric | Value |")
            lines.append("|---|---|")
            for k, v in metrics.items():
                lines.append(f"| {k} | {_fmt(v)} |")
            lines.append("")
        frameworks = f.get("frameworks") or []
        if frameworks:
            lines.append("**Governance references:**")
            for fr in frameworks:
                lines.append(f"- {fr.get('framework')}: {fr.get('reference')}. {fr.get('note')}")
            lines.append("")
    return "\n".join(lines)


def _finite(obj):
    """Replace NaN and infinite floats with None, which JSON allows."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def to_json(report: dict, indent: int = 2) -> str:
    """Serialize a report as strict JSON. NaN and infinite values become null."""
    return json.dumps(_finite(report), indent=indent, default=str, allow_nan=False)
