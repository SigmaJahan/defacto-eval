"""Judge and reward-model reliability analysis.

The single entry point is :func:`analyze_judge`, which bundles agreement,
calibration, risk-coverage and abstention into one auditable result.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._validate import (
    InputError,
    check_fraction,
    distinct_keys,
    label_warnings,
    same_length,
)
from .agreement import agreement, cohen_kappa, fleiss_kappa
from .calibration import ece, reliability_curve
from .metrics import classification_report, confusion_matrix
from .risk_coverage import abstention_summary, confident_errors, risk_coverage

__all__ = [
    "analyze_judge",
    "cohen_kappa",
    "fleiss_kappa",
    "agreement",
    "ece",
    "reliability_curve",
    "risk_coverage",
    "confident_errors",
    "abstention_summary",
    "classification_report",
    "confusion_matrix",
]


def _subgroup_bias(gold, judge, groups) -> dict:
    """Per-group accuracy and kappa, plus the maximum between-group gap."""
    from collections import defaultdict

    by: dict = defaultdict(lambda: {"g": [], "j": []})
    for g, j, grp in zip(gold, judge, groups, strict=False):
        by[grp]["g"].append(g)
        by[grp]["j"].append(j)
    rows = {}
    for grp, d in sorted(by.items(), key=lambda kv: str(kv[0])):
        g = d["g"]
        j = d["j"]
        acc = sum(
            1 for a, b in zip(g, j, strict=False) if a is not None and b is not None and a == b
        ) / max(sum(1 for a, b in zip(g, j, strict=False) if a is not None and b is not None), 1)
        rows[str(grp)] = {
            "n": len(g),
            "accuracy": acc,
            "kappa": cohen_kappa(g, j),
        }
    accs = [r["accuracy"] for r in rows.values()]
    gap = (max(accs) - min(accs)) if accs else float("nan")
    return {"per_group": rows, "max_accuracy_gap": gap}


def _answered_confidence(confidence: list, answered_idx: np.ndarray) -> np.ndarray:
    """Confidence on answered rows, which must be numbers in [0, 1].

    Abstained rows may carry any confidence, including ``None``.
    """
    out = np.empty(answered_idx.size, dtype=float)
    for k, i in enumerate(answered_idx):
        v = confidence[i]
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise InputError(
                f"confidence[{int(i)}] is {v!r}. Every answered row needs a confidence in [0, 1]."
            ) from None
        if not 0.0 <= f <= 1.0:
            raise InputError(f"confidence[{int(i)}] is {v!r}, outside [0, 1]")
        out[k] = f
    return out


def analyze_judge(
    gold: Sequence,
    judge: Sequence,
    confidence: Sequence[float] | None = None,
    groups: Sequence | None = None,
    clusters: Sequence | None = None,
    labels: Sequence | None = None,
    ci: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 0,
    confident_threshold: float = 0.8,
) -> dict:
    """Full reliability analysis of an LLM judge (or reward model) vs gold labels.

    Parameters
    ----------
    gold:
        Ground-truth labels.
    judge:
        Judge's predictions; ``None`` marks an abstention.
    confidence:
        Optional judge confidence in ``[0, 1]`` per row. Enables calibration and
        risk-coverage sections.
    groups:
        Optional subgroup ids (one per row) for a bias/parity breakdown.
    clusters:
        Optional cluster ids (one per row) for cluster-bootstrap confidence
        intervals on kappa.
    labels:
        Category labels, inferred when omitted.
    ci:
        Compute a bootstrap CI on kappa.
    n_bootstrap, seed:
        Bootstrap parameters.
    confident_threshold:
        Confidence above which an answer is "confident" for the
        confident-error audit.

    Returns
    -------
    dict
        A JSON-serializable result with ``agreement``, ``calibration``,
        ``risk_coverage``, ``abstention``, ``confident_errors`` and (when
        ``groups`` is given) ``subgroup_bias`` sections. ``warnings`` lists
        label mismatches between gold and judge, such as a label only the
        judge uses or two labels that differ only in case.
    """
    gold = list(gold)
    judge = list(judge)
    confidence = None if confidence is None else list(confidence)
    groups = None if groups is None else list(groups)
    clusters = None if clusters is None else list(clusters)
    same_length(gold=gold, judge=judge, confidence=confidence, groups=groups, clusters=clusters)
    check_fraction(confident_threshold, "confident_threshold", closed=True)
    if groups is not None:
        distinct_keys(groups, "groups")
    answered_mask = np.array([j is not None for j in judge], dtype=bool)
    answered_idx = np.nonzero(answered_mask)[0]
    if confidence is not None:
        conf_ans = _answered_confidence(confidence, answered_idx)

    result: dict = {
        "agreement": agreement(
            gold,
            judge,
            labels=labels,
            clusters=clusters,
            ci=ci,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "abstention": abstention_summary(gold, judge),
        "classification": classification_report(gold, judge, labels=labels),
        "warnings": label_warnings(gold, judge),
    }

    # Confidence-based metrics are computed over answered items only.
    if confidence is not None:
        correct_ans = np.array([g == j for g, j in zip(gold, judge, strict=False)], dtype=bool)[
            answered_mask
        ]
        result["calibration"] = ece(conf_ans, correct_ans)
        result["calibration"]["reliability_curve"] = reliability_curve(conf_ans, correct_ans)
        result["risk_coverage"] = risk_coverage(conf_ans, correct_ans)
        ce = confident_errors(conf_ans, correct_ans, threshold=confident_threshold)
        # Report rows of the caller's data, not positions among answered items.
        ce["confident_error_indices"] = [
            int(answered_idx[i]) for i in ce["confident_error_indices"]
        ]
        result["confident_errors"] = ce

    if groups is not None:
        result["subgroup_bias"] = _subgroup_bias(gold, judge, groups)

    return result
