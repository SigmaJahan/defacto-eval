import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from defacto.viz import (  # noqa: E402
    bootstrap_histogram,
    containment_histogram,
    identity_probe_bar,
    judge_dashboard,
    plot_confusion_matrix,
    reliability_diagram,
    reward_drift_plot,
    reward_success_scatter,
    risk_coverage_curve,
)


def _save(fig):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "fig.png")
        fig.savefig(p)
        assert os.path.exists(p)


def test_reliability_diagram():
    fig = reliability_diagram([0.1, 0.4, 0.9], [0, 1, 1], n_bins=3)
    _save(fig)


def test_plot_confusion_matrix():
    fig = plot_confusion_matrix(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    _save(fig)


def test_risk_coverage_curve():
    fig = risk_coverage_curve([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0])
    _save(fig)


def test_reward_success_scatter():
    fig = reward_success_scatter([0.9, 0.2, 0.8, 0.1], [0, 1, 1, 0])
    _save(fig)


def test_reward_drift_plot():
    fig = reward_drift_plot([1.0, 1.2, 1.5, 2.0], [0, 1, 2, 3])
    _save(fig)


def test_containment_histogram():
    fig = containment_histogram([0.1, 0.2, 0.9, 0.95])
    _save(fig)


def test_identity_probe_bar():
    fig = identity_probe_bar(0.9, 0.5, ci=(0.8, 1.0))
    _save(fig)


def test_bootstrap_histogram():
    fig = bootstrap_histogram([0.4, 0.5, 0.6, 0.5, 0.45], 0.5, ci=(0.42, 0.58))
    _save(fig)


def test_judge_dashboard():
    gold = ["a"] * 20 + ["b"] * 20
    judge = ["a"] * 18 + ["b"] * 2 + ["a"] * 4 + ["b"] * 16
    conf = [0.9] * 40
    fig = judge_dashboard(gold, judge, confidence=conf)
    _save(fig)


def test_judge_dashboard_without_confidence():
    fig = judge_dashboard(["a", "b"], ["a", "b"])
    _save(fig)
