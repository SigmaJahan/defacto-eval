"""Risk-coverage, confident-error, and abstention analysis.

These metrics express the core trade-off from regulated-domain evaluation:
risk (error among answered items) versus coverage (share of items answered).
A system that abstains or refuses low-confidence answers trades coverage for
lower risk; the audit reports where confident-but-wrong answers survive —
"confident errors that pass the checks".
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def risk_coverage(
    confidences: Sequence[float],
    correct: Sequence,
    abstained: Optional[Sequence] = None,
    n_thresholds: int = 50,
) -> dict:
    """Risk-coverage curve for a judge/verifier with confidence scores.

    ``abstained`` (optional) is a boolean mask; abstained items are never
    counted as covered. ``correct`` should align with the full sequence.
    """
    conf = np.asarray(confidences, dtype=float)
    y = np.asarray(correct, dtype=int).astype(bool)
    if conf.shape != y.shape:
        raise ValueError("confidences and correct must have equal length")
    if abstained is None:
        abstained = np.zeros(conf.shape, dtype=bool)
    else:
        abstained = np.asarray(abstained, dtype=bool)
        if abstained.shape != conf.shape:
            raise ValueError("abstained must have the same length as confidences")
    answered = ~abstained
    n_answered = int(answered.sum())
    if n_answered == 0:
        return {"thresholds": [], "coverage": [], "risk": [], "n_answered": 0}

    thresholds = np.linspace(1.0, 0.0, n_thresholds)
    coverage = np.empty(n_thresholds)
    risk = np.empty(n_thresholds)
    n_covered = np.empty(n_thresholds, dtype=int)
    for t, thr in enumerate(thresholds):
        covered = answered & (conf >= thr)
        n_covered[t] = int(covered.sum())
        coverage[t] = n_covered[t] / n_answered
        risk[t] = float(np.mean(~y[covered])) if n_covered[t] else 0.0
    return {
        "thresholds": thresholds.tolist(),
        "coverage": coverage.tolist(),
        "risk": risk.tolist(),
        "n_covered": n_covered.tolist(),
        "n_answered": n_answered,
    }


def confident_errors(
    confidences: Sequence[float],
    correct: Sequence,
    threshold: float = 0.8,
    abstained: Optional[Sequence] = None,
) -> dict:
    """Confident-but-wrong items: high-confidence answers that fail the check."""
    conf = np.asarray(confidences, dtype=float)
    y = np.asarray(correct, dtype=int).astype(bool)
    if abstained is None:
        abstained = np.zeros(conf.shape, dtype=bool)
    else:
        abstained = np.asarray(abstained, dtype=bool)
    answered = ~abstained
    covered = answered & (conf >= threshold)
    errors = covered & ~y
    n_covered = int(covered.sum())
    return {
        "threshold": threshold,
        "n_answered": int(answered.sum()),
        "n_confident": n_covered,
        "n_confident_errors": int(errors.sum()),
        "confident_error_rate": float(errors.sum() / n_covered) if n_covered else 0.0,
        "confident_error_indices": np.nonzero(errors)[0].tolist(),
    }


def abstention_summary(gold: Sequence, judge: Sequence) -> dict:
    """Summary of abstention: how often the judge refuses and its effect on accuracy."""
    gold = list(gold)
    judge = list(judge)
    if len(gold) != len(judge):
        raise ValueError("gold and judge must have equal length")
    abstained = [j is None for j in judge]
    answered = [not a for a in abstained]
    n_total = len(gold)
    n_answered = int(sum(answered))
    n_abstained = n_total - n_answered
    correct_answered = sum(
        1 for g, j, a in zip(gold, judge, answered) if a and g == j
    )
    return {
        "n_total": n_total,
        "n_answered": n_answered,
        "n_abstained": n_abstained,
        "abstention_rate": n_abstained / n_total if n_total else 0.0,
        "accuracy_answered": correct_answered / n_answered if n_answered else float("nan"),
    }
