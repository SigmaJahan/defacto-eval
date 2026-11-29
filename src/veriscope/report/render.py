"""Render an audit report to Markdown or JSON."""

from __future__ import annotations

import json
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
    lines: list[str] = ["# VeriScope Audit Report", ""]
    if meta:
        target = meta.get("target") or "—"
        lines.append(f"- **Target:** {target}")
        lines.append(f"- **Generated:** {meta.get('generated_at', '—')}")
        lines.append(f"- **Tool:** veriscope {meta.get('version', '?')}")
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
                lines.append(
                    f"- {fr.get('framework')} — {fr.get('reference')}: {fr.get('note')}"
                )
            lines.append("")
    return "\n".join(lines)


def to_json(report: dict, indent: int = 2) -> str:
    return json.dumps(report, indent=indent, default=str)
