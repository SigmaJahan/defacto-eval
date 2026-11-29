import numpy as np
import pytest

from defacto.monitoring import distribution_drift, ks_two_sample, psi
from defacto.report import drift_findings


def test_psi_identical_is_zero():
    a = np.random.default_rng(0).normal(0, 1, 1000)
    res = psi(a, a, bins=10)
    assert res["psi"] == pytest.approx(0.0, abs=1e-9)
    assert res["verdict"] == "stable"


def test_psi_shift_is_significant():
    a = np.random.default_rng(0).normal(0, 1, 2000)
    b = np.random.default_rng(1).normal(2, 1, 2000)
    res = psi(a, b, bins=10)
    assert res["psi"] > 0.25
    assert res["verdict"] == "significant_shift"
    assert len(res["bins"]) == 10


def test_ks_same_distribution_not_significant():
    a = np.random.default_rng(0).normal(0, 1, 2000)
    b = np.random.default_rng(1).normal(0, 1, 2000)
    res = ks_two_sample(a, b)
    assert res["significant"] is False
    assert res["p_value"] > 0.05


def test_ks_different_distribution_significant():
    a = np.random.default_rng(0).normal(0, 1, 2000)
    b = np.random.default_rng(1).normal(1, 1, 2000)
    res = ks_two_sample(a, b)
    assert res["d"] > 0.2
    assert res["significant"] is True


def test_distribution_drift_shape():
    a = np.random.default_rng(0).normal(0, 1, 500)
    b = np.random.default_rng(1).normal(1, 1, 500)
    res = distribution_drift(a, b)
    assert set(res.keys()) == {"psi", "ks"}


def test_drift_findings():
    fs = drift_findings(
        {
            "psi": {"psi": 0.3, "verdict": "significant_shift", "n_expected": 100, "n_actual": 100},
            "ks": {
                "d": 0.4,
                "p_value": 0.001,
                "significant": True,
                "n_expected": 100,
                "n_actual": 100,
            },
        }
    )
    assert len(fs) == 2
    assert fs[0]["severity"] == "high"
    assert fs[1]["severity"] == "medium"
