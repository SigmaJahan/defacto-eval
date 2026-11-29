"""Visualization for VeriScope results (requires the optional ``viz`` extra)."""

from __future__ import annotations

from .plots import (
    bootstrap_histogram,
    containment_histogram,
    identity_probe_bar,
    judge_dashboard,
    plot_confusion_matrix,
    reliability_diagram,
    reward_drift_plot,
    reward_success_scatter,
    risk_coverage_curve,
    save_figure,
)

__all__ = [
    "reliability_diagram",
    "plot_confusion_matrix",
    "risk_coverage_curve",
    "reward_success_scatter",
    "reward_drift_plot",
    "containment_histogram",
    "identity_probe_bar",
    "bootstrap_histogram",
    "judge_dashboard",
    "save_figure",
]
