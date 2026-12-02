"""Distribution drift and stability metrics for production monitoring.

Population Stability Index (PSI) and the two-sample Kolmogorov-Smirnov (KS)
statistic are the two shift measures used most often in model risk management.
PSI summarizes how a score distribution moved between a reference window and a
monitoring window. KS tests whether the two samples could come from the same
distribution. Both run on NumPy only.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .._validate import InputError, check_int, finite_rows, numeric_array


def _sample(values: ArrayLike, name: str, nan_policy: str) -> tuple[np.ndarray, int]:
    """Check one sample. Returns the finite values and how many were dropped."""
    a = numeric_array(values, name)
    clean, dropped = finite_rows({name: a}, nan_policy=nan_policy)
    a = clean[name]
    if a.size == 0:
        raise InputError(f"{name} has no finite values")
    return a, int(dropped.size)


def _psi_verdict(psi: float) -> str:
    if psi < 0.1:
        return "stable"
    if psi < 0.25:
        return "moderate_shift"
    return "significant_shift"


def psi(
    expected: ArrayLike,
    actual: ArrayLike,
    bins: int = 10,
    epsilon: float = 1e-6,
    nan_policy: str = "raise",
) -> dict:
    """Population Stability Index between a reference and a monitoring sample.

    Bins are fixed-width over the combined range of both samples. The epsilon
    term prevents log-of-zero; the per-bin proportions are renormalized so they
    still sum to one.

    Thresholds follow credit-risk practice: below 0.10 is stable, 0.10 to 0.25
    is a moderate shift worth review, and 0.25 or above is a significant shift.

    A NaN or infinite value raises an error unless ``nan_policy="omit"``,
    which drops it from its own sample and reports the count.
    """
    exp, drop_e = _sample(expected, "expected", nan_policy)
    act, drop_a = _sample(actual, "actual", nan_policy)
    check_int(bins, "bins", 2)
    if not epsilon > 0:
        raise InputError(f"epsilon must be positive, got {epsilon!r}")
    lo = min(float(exp.min()), float(act.min()))
    hi = max(float(exp.max()), float(act.max()))
    n_e = exp.size
    n_a = act.size

    if hi <= lo:
        return {
            "psi": 0.0,
            "verdict": "stable",
            "n_expected": n_e,
            "n_actual": n_a,
            "n_dropped_expected": drop_e,
            "n_dropped_actual": drop_a,
            "bins": [],
        }

    edges = np.linspace(lo, hi, bins + 1)
    e_hist, _ = np.histogram(exp, bins=edges)
    a_hist, _ = np.histogram(act, bins=edges)
    e_prop = (e_hist + epsilon) / (n_e + epsilon * bins)
    a_prop = (a_hist + epsilon) / (n_a + epsilon * bins)

    contribution = (a_prop - e_prop) * np.log(a_prop / e_prop)
    value = float(contribution.sum())

    table = [
        {
            "bin": i,
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "expected_count": int(e_hist[i]),
            "actual_count": int(a_hist[i]),
            "expected_pct": float(e_prop[i]),
            "actual_pct": float(a_prop[i]),
            "contribution": float(contribution[i]),
        }
        for i in range(bins)
    ]

    return {
        "psi": value,
        "verdict": _psi_verdict(value),
        "n_expected": n_e,
        "n_actual": n_a,
        "n_dropped_expected": drop_e,
        "n_dropped_actual": drop_a,
        "bins": table,
    }


def _kolmogorov_sf(x: float) -> float:
    """Kolmogorov survival function Q_ks(x), evaluated by its series expansion."""
    if x <= 0.0:
        return 1.0
    if x > 5.0:
        return 0.0
    total = 0.0
    for k in range(1, 100000):
        term = (-1.0) ** (k - 1) * math.exp(-2.0 * k * k * x * x)
        total += term
        if abs(term) < 1e-14 * max(1.0, abs(total)):
            break
    return float(np.clip(2.0 * total, 0.0, 1.0))


def ks_two_sample(
    expected: ArrayLike,
    actual: ArrayLike,
    nan_policy: str = "raise",
) -> dict:
    """Two-sample Kolmogorov-Smirnov statistic with an asymptotic p-value.

    The p-value uses the asymptotic Kolmogorov distribution and is labelled as
    such. For small samples it is an approximation, not an exact test.
    """
    exp, drop_e = _sample(expected, "expected", nan_policy)
    act, drop_a = _sample(actual, "actual", nan_policy)
    n = exp.size
    m = act.size

    points = np.unique(np.concatenate([exp, act]))
    fx = np.searchsorted(np.sort(exp), points, side="right") / n
    fy = np.searchsorted(np.sort(act), points, side="right") / m
    d = float(np.max(np.abs(fx - fy)))

    scaled = math.sqrt(n * m / (n + m)) * d
    p_value = _kolmogorov_sf(scaled)

    return {
        "d": d,
        "scaled": scaled,
        "p_value": p_value,
        "n_expected": n,
        "n_actual": m,
        "n_dropped_expected": drop_e,
        "n_dropped_actual": drop_a,
        "significant": p_value < 0.05,
    }


def distribution_drift(
    expected: ArrayLike,
    actual: ArrayLike,
    bins: int = 10,
    epsilon: float = 1e-6,
    nan_policy: str = "raise",
) -> dict:
    """Combined drift report: PSI plus the two-sample KS statistic."""
    return {
        "psi": psi(expected, actual, bins=bins, epsilon=epsilon, nan_policy=nan_policy),
        "ks": ks_two_sample(expected, actual, nan_policy=nan_policy),
    }
