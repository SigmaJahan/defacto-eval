"""Confidence calibration for LLM judges and reward models.

A well-calibrated judge reports confidence that matches its empirical accuracy.
Calibration error is the gap between the two; a large gap is a silent-failure
signal ("the judge is confidently wrong").
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._validate import InputError, check_choice, check_int, finite_rows, numeric_array


def _conf_correct(confidences, correct) -> tuple[np.ndarray, np.ndarray]:
    """Check confidences (finite, in [0, 1]) and align them with ``correct``."""
    conf = numeric_array(confidences, "confidences")
    finite_rows({"confidences": conf})
    y = np.asarray(correct)
    if y.shape != conf.shape:
        raise InputError(
            f"confidences and correct must have equal length, got {conf.size} and {y.size}"
        )
    bad = np.nonzero((conf < 0) | (conf > 1))[0]
    if bad.size:
        raise InputError(
            f"confidences must be in [0, 1], got {conf[bad[0]]!r} at row {int(bad[0])}"
        )
    return conf, y.astype(int).astype(bool)


def _bin_indices(conf: np.ndarray, n_bins: int, scheme: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (bin_assignments, bin_edges) for confidence values in [0, 1]."""
    if scheme == "equal_width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
        return bins, edges
    if scheme == "equal_mass":
        quantiles = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        quantiles[0] = 0.0
        quantiles[-1] = 1.0 + 1e-12
        bins = np.digitize(conf, quantiles[1:-1])
        return bins, quantiles
    raise ValueError(f"unknown scheme {scheme!r}; use 'equal_width' or 'equal_mass'")


def reliability_curve(
    confidences: Sequence[float],
    correct: Sequence,
    n_bins: int = 10,
    scheme: str = "equal_width",
) -> dict:
    """Binned confidence vs accuracy (a reliability diagram's data)."""
    conf, y = _conf_correct(confidences, correct)
    check_int(n_bins, "n_bins", 1)
    check_choice(scheme, "scheme", ("equal_width", "equal_mass"))
    bins, edges = _bin_indices(conf, n_bins, scheme)
    bin_conf = np.full(n_bins, np.nan)
    bin_acc = np.full(n_bins, np.nan)
    bin_count = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = bins == b
        bin_count[b] = int(sel.sum())
        if bin_count[b]:
            bin_conf[b] = float(conf[sel].mean())
            bin_acc[b] = float(y[sel].mean())
    return {
        "n_bins": n_bins,
        "scheme": scheme,
        "bin_edges": edges.tolist(),
        "bin_confidence": bin_conf.tolist(),
        "bin_accuracy": bin_acc.tolist(),
        "bin_count": bin_count.tolist(),
    }


def ece(
    confidences: Sequence[float],
    correct: Sequence,
    n_bins: int = 15,
    scheme: str = "equal_width",
) -> dict:
    """Expected calibration error (ECE) and maximum calibration error (MCE)."""
    conf, y = _conf_correct(confidences, correct)
    check_int(n_bins, "n_bins", 1)
    check_choice(scheme, "scheme", ("equal_width", "equal_mass"))
    n = conf.size
    if n == 0:
        return {"ece": float("nan"), "mce": float("nan"), "n": 0}
    bins, edges = _bin_indices(conf, n_bins, scheme)
    ece_acc = 0.0
    mce = 0.0
    detail: list[dict | None] = []
    for b in range(n_bins):
        sel = bins == b
        count = int(sel.sum())
        if count == 0:
            detail.append(None)
            continue
        acc = float(y[sel].mean())
        conf_mean = float(conf[sel].mean())
        gap = abs(acc - conf_mean)
        ece_acc += (count / n) * gap
        mce = max(mce, gap)
        detail.append({"bin": b, "count": count, "confidence": conf_mean, "accuracy": acc})
    return {"ece": ece_acc, "mce": mce, "n": n, "n_bins": n_bins, "scheme": scheme, "bins": detail}
