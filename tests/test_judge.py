import pytest

from veriscope.judge import analyze_judge
from veriscope.judge.calibration import ece, reliability_curve
from veriscope.judge.risk_coverage import (
    abstention_summary,
    confident_errors,
    risk_coverage,
)


def test_ece_perfectly_calibrated():
    conf = [0.5] * 10
    correct = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert ece(conf, correct)["ece"] == pytest.approx(0.0, abs=1e-9)


def test_ece_miscalibrated():
    conf = [0.9] * 10
    correct = [0] * 10
    res = ece(conf, correct)
    assert res["ece"] == pytest.approx(0.9)


def test_reliability_curve_counts_sum():
    conf = [0.1, 0.2, 0.3, 0.9, 0.95]
    correct = [0, 0, 1, 1, 1]
    rc = reliability_curve(conf, correct, n_bins=5)
    assert sum(rc["bin_count"]) == 5


def test_risk_coverage():
    conf = [0.9, 0.8, 0.7, 0.6]
    correct = [1, 0, 1, 0]
    rc = risk_coverage(conf, correct, n_thresholds=5)
    assert rc["n_answered"] == 4
    assert rc["risk"][-1] == pytest.approx(0.5)  # full coverage
    assert rc["coverage"][-1] == pytest.approx(1.0)


def test_confident_errors():
    conf = [0.9, 0.8, 0.7, 0.6]
    correct = [1, 0, 1, 0]
    ce = confident_errors(conf, correct, threshold=0.8)
    assert ce["n_confident"] == 2
    assert ce["n_confident_errors"] == 1
    assert ce["confident_error_rate"] == pytest.approx(0.5)


def test_abstention_summary():
    out = abstention_summary([1, 1, 0], [1, None, 0])
    assert out["n_answered"] == 2
    assert out["n_abstained"] == 1
    assert out["accuracy_answered"] == pytest.approx(1.0)


def test_analyze_judge_end_to_end():
    gold = ["a"] * 30 + ["b"] * 30
    judge = ["a"] * 28 + ["b"] * 2 + ["a"] * 6 + ["b"] * 24
    confidence = [0.9] * 60
    groups = ["g1"] * 30 + ["g2"] * 30
    res = analyze_judge(
        gold, judge, confidence=confidence, groups=groups, n_bootstrap=100, seed=0
    )
    assert "agreement" in res and "calibration" in res
    assert "subgroup_bias" in res and "confident_errors" in res
    assert res["agreement"]["kappa"] > 0.5
